# ==============================================================
# REALTY INSIGHT PRO
# Complete Real Estate Analytics and AI Application
# R Shiny + Machine Learning + Groq + Camera + Voice Assistant
# ==============================================================

library(shiny)
library(ggplot2)
library(dplyr)
library(DT)
library(randomForest)
library(httr2)
library(jsonlite)
library(commonmark)

options(shiny.maxRequestSize = 25 * 1024^2)

# ==============================================================
# 1. CONFIGURATION
# ==============================================================

GROQ_URL <- "https://api.groq.com/openai/v1/chat/completions"

GROQ_MODEL <- "openai/gpt-oss-120b"

# ==============================================================
# 2. LOAD DATASET
# ==============================================================

DATA_FILE <- "Housing.csv"

DATA_URL <- paste0(
  "https://raw.githubusercontent.com/",
  "amankharwal/Website-data/master/Housing.csv"
)

if (!file.exists(DATA_FILE)) {
  try(
    download.file(
      DATA_URL,
      DATA_FILE,
      mode = "wb",
      quiet = TRUE
    ),
    silent = TRUE
  )
}

if (!file.exists(DATA_FILE)) {
  stop(
    paste(
      "Housing.csv was not found.",
      "Place Housing.csv in the same folder as app.R."
    )
  )
}

housing <- read.csv(
  DATA_FILE,
  stringsAsFactors = FALSE
)

required_columns <- c(
  "price",
  "area",
  "bedrooms",
  "bathrooms",
  "stories",
  "mainroad",
  "guestroom",
  "basement",
  "hotwaterheating",
  "airconditioning",
  "parking",
  "prefarea",
  "furnishingstatus"
)

missing_columns <- setdiff(
  required_columns,
  names(housing)
)

if (length(missing_columns) > 0) {
  stop(
    paste(
      "Dataset is missing:",
      paste(missing_columns, collapse = ", ")
    )
  )
}

housing <- housing %>%
  select(all_of(required_columns)) %>%
  na.omit()

factor_columns <- c(
  "mainroad",
  "guestroom",
  "basement",
  "hotwaterheating",
  "airconditioning",
  "prefarea",
  "furnishingstatus"
)

housing[factor_columns] <- lapply(
  housing[factor_columns],
  factor
)

# ==============================================================
# 3. TRAIN MACHINE LEARNING MODELS
# ==============================================================

set.seed(42)

train_indices <- sample(
  seq_len(nrow(housing)),
  size = floor(0.80 * nrow(housing))
)

train_data <- housing[train_indices, ]
test_data <- housing[-train_indices, ]

linear_model <- lm(
  price ~ .,
  data = train_data
)

rf_model <- randomForest(
  price ~ .,
  data = train_data,
  ntree = 150,
  importance = TRUE
)

linear_predictions <- predict(
  linear_model,
  newdata = test_data
)

rf_predictions <- predict(
  rf_model,
  newdata = test_data
)

calculate_metrics <- function(actual, predicted) {
  
  data.frame(
    MAE = mean(abs(actual - predicted)),
    RMSE = sqrt(mean((actual - predicted)^2)),
    R2 = 1 - sum((actual - predicted)^2) /
      sum((actual - mean(actual))^2)
  )
}

linear_metrics <- calculate_metrics(
  test_data$price,
  linear_predictions
)

rf_metrics <- calculate_metrics(
  test_data$price,
  rf_predictions
)

performance <- data.frame(
  Model = c(
    "Linear Regression",
    "Random Forest"
  ),
  MAE = c(
    linear_metrics$MAE,
    rf_metrics$MAE
  ),
  RMSE = c(
    linear_metrics$RMSE,
    rf_metrics$RMSE
  ),
  R2 = c(
    linear_metrics$R2,
    rf_metrics$R2
  )
)

# ==============================================================
# 4. PROPERTY PREDICTION FUNCTION
# ==============================================================

predict_property <- function(values, model_name) {
  
  new_data <- as.data.frame(values)
  
  for (col in factor_columns) {
    
    new_data[[col]] <- factor(
      new_data[[col]],
      levels = levels(housing[[col]])
    )
    
  }
  
  if (model_name == "Random Forest") {
    
    return(
      as.numeric(
        predict(
          rf_model,
          newdata = new_data
        )
      )
    )
    
  }
  
  as.numeric(
    predict(
      linear_model,
      newdata = new_data
    )
  )
  
}

# ==============================================================
# 5. USER INTERFACE
# ==============================================================

ui <- fluidPage(
  
  tags$head(
    
    tags$title("REALTY INSIGHT PRO"),
    
    tags$meta(
      name = "viewport",
      content = "width=device-width, initial-scale=1"
    ),
    
    # ----------------------------------------------------------
    # CSS DESIGN AND ANIMATIONS
    # ----------------------------------------------------------
    
    tags$style(HTML("

      * {
        box-sizing: border-box;
      }

      body {
        background: #edf3f6;
        color: #172d42;
        font-family: Arial, sans-serif;
        margin: 0;
      }

      /* SIDEBAR */

      #sidebar {
        position: fixed;
        top: 0;
        left: 0;
        bottom: 0;
        width: 260px;
        background: #102c45;
        color: white;
        padding: 25px 15px;
        overflow-y: auto;
        z-index: 1000;
        box-shadow: 5px 0 20px rgba(0,0,0,.08);
      }

      .brand {
        font-size: 22px;
        font-weight: 800;
        margin: 10px 5px;
        line-height: 1.3;
      }

      .brand-sub {
        font-size: 10px;
        color: #a5bdce;
        letter-spacing: 2px;
        margin: 10px 5px 35px;
      }

      .nav-heading {
        color: #b4c8d7;
        font-size: 13px;
        margin: 20px 8px 12px;
      }

      .nav-button {
        width: 100%;
        display: block;
        text-align: left;
        background: transparent;
        border: none;
        color: #f0f6fb;
        padding: 14px 12px;
        border-radius: 11px;
        margin: 5px 0;
        font-size: 14px;
        font-weight: 700;
        transition: all .25s ease;
      }

      .nav-button:hover {
        background: #194967;
        transform: translateX(5px);
        color: white;
      }

      .nav-button.active {
        background: #0aa0ad;
        color: white;
        box-shadow: 0 6px 18px rgba(10,160,173,.3);
      }

      .system-pill {
        display: inline-block;
        background: #effcfc;
        color: #17364a;
        border: 2px solid #0aa0ad;
        padding: 10px 13px;
        border-radius: 30px;
        font-weight: 800;
        font-size: 13px;
      }

      /* MAIN CONTENT */

      #main_area {
        margin-left: 260px;
        padding: 28px 30px;
        min-height: 100vh;
      }

      h2 {
        font-size: 30px;
        font-weight: 800;
        color: #172d42;
      }

      h3, h4 {
        font-weight: 750;
        color: #172d42;
      }

      .subtitle {
        color: #61778d;
        font-size: 15px;
        margin-bottom: 22px;
      }

      /* METRIC CARDS */

      .metric-card {
        background: white;
        border: 1px solid #d5e1e9;
        border-top: 6px solid #0aa0ad;
        border-radius: 16px;
        padding: 20px;
        min-height: 135px;
        margin: 8px 0;
        box-shadow: 0 4px 18px rgba(16,44,69,.05);
        animation: cardEntrance .7s ease both;
        transition: all .3s ease;
      }

      .metric-card:hover {
        transform: translateY(-8px) scale(1.02);
        box-shadow: 0 15px 28px rgba(10,160,173,.17);
      }

      .metric-label {
        font-size: 12px;
        font-weight: 800;
        color: #61778d;
        letter-spacing: 1.5px;
      }

      .metric-value {
        font-size: 31px;
        font-weight: 800;
        color: #172d42;
        margin-top: 8px;
      }

      .metric-note {
        font-size: 12px;
        color: #61778d;
      }

      /* PANELS */

      .panel {
        background: white;
        border: 1px solid #d5e1e9;
        border-radius: 16px;
        padding: 21px;
        margin: 15px 0;
        box-shadow: 0 4px 18px rgba(16,44,69,.05);
        animation: panelEntrance .7s ease both;
      }

      .status-pill {
        display: inline-block;
        border: 2px solid #0aa0ad;
        background: #effcfc;
        color: #17364a;
        padding: 8px 14px;
        border-radius: 30px;
        font-weight: 700;
      }

      /* BUTTONS */

      .btn-primary {
        background: #0aa0ad !important;
        border: none !important;
        border-radius: 9px !important;
        font-weight: 700 !important;
        transition: all .25s ease !important;
      }

      .btn-primary:hover {
        transform: translateY(-3px) scale(1.02);
        box-shadow: 0 7px 20px rgba(10,160,173,.3);
      }

      .btn-danger {
        border-radius: 9px !important;
      }

      .form-control, .selectize-input {
        border-radius: 9px !important;
        border: 1px solid #cad9e2 !important;
      }

      /* CHAT */

      .chat-window {
        height: 430px;
        overflow-y: auto;
        background: #f5f9fb;
        padding: 17px;
        border: 1px solid #d6e2ea;
        border-radius: 14px;
      }

      .chat-user {
        background: #d8f2f3;
        padding: 14px;
        margin: 12px 0 12px 12%;
        border-radius: 13px 13px 2px 13px;
        overflow-wrap: anywhere;
        animation: chatEntrance .35s ease;
      }

      .chat-ai {
        background: white;
        border: 1px solid #d6e2ea;
        padding: 15px;
        margin: 12px 12% 12px 0;
        border-radius: 13px 13px 13px 2px;
        overflow-wrap: anywhere;
        animation: chatEntrance .35s ease;
      }

      .chat-ai table {
        border-collapse: collapse;
        width: 100%;
      }

      .chat-ai th, .chat-ai td {
        border: 1px solid #d6e2ea;
        padding: 8px;
        text-align: left;
      }

      .chat-ai pre {
        background: #edf3f6;
        padding: 12px;
        border-radius: 8px;
        overflow-x: auto;
      }

      .chat-ai p {
        line-height: 1.6;
      }

      /* CAMERA */

      .camera-box {
        background: #102c45;
        padding: 14px;
        border-radius: 15px;
      }

      #live_video {
        display: block;
        width: 100%;
        max-height: 450px;
        min-height: 180px;
        background: black;
        object-fit: contain;
        border-radius: 10px;
      }

      #captured_image {
        width: 100%;
        max-height: 550px;
        object-fit: contain;
        background: #101820;
        border-radius: 10px;
        cursor: crosshair;
      }

      .camera-status {
        color: #0aa0ad;
        font-weight: 700;
      }

      /* VOICE */

      .voice-panel {
        background: linear-gradient(135deg, #102c45, #17627a);
        color: white;
        padding: 18px;
        border-radius: 14px;
        animation: glow 3s infinite;
      }

      .voice-icon {
        font-size: 36px;
        animation: pulse 1.5s infinite;
      }

      /* ANIMATIONS */

      @keyframes cardEntrance {
        from {
          opacity: 0;
          transform: translateY(25px);
        }
        to {
          opacity: 1;
          transform: translateY(0);
        }
      }

      @keyframes panelEntrance {
        from {
          opacity: 0;
          transform: translateY(18px);
        }
        to {
          opacity: 1;
          transform: translateY(0);
        }
      }

      @keyframes chatEntrance {
        from {
          opacity: 0;
          transform: translateY(10px);
        }
        to {
          opacity: 1;
          transform: translateY(0);
        }
      }

      @keyframes pulse {
        0%, 100% {
          transform: scale(1);
          opacity: 1;
        }
        50% {
          transform: scale(1.12);
          opacity: .7;
        }
      }

      @keyframes glow {
        0%, 100% {
          box-shadow: 0 4px 15px rgba(10,160,173,.08);
        }
        50% {
          box-shadow: 0 8px 28px rgba(10,160,173,.3);
        }
      }

      /* MOBILE */

      @media(max-width: 850px) {
        #sidebar {
          position: relative;
          width: 100%;
          height: auto;
        }

        #main_area {
          margin-left: 0;
          padding: 15px;
        }

        .metric-value {
          font-size: 25px;
        }
      }

    ")),
    
    # ----------------------------------------------------------
    # CAMERA + VOICE JAVASCRIPT
    # ----------------------------------------------------------
    
    tags$script(HTML("

      // CAMERA

      let cameraStream = null;
      let capturedImage = null;
      let cameraMode = 'reference';

      function cameraStatus(message) {
        Shiny.setInputValue(
          'camera_status',
          message,
          {priority: 'event'}
        );
      }

      function cameraError(message) {
        Shiny.setInputValue(
          'camera_error',
          message,
          {priority: 'event'}
        );
      }

      async function startCamera() {

        const video = document.getElementById('live_video');

        try {

          if (!navigator.mediaDevices ||
              !navigator.mediaDevices.getUserMedia) {

            throw new Error(
              'Camera requires HTTPS or localhost. Open this app in Chrome.'
            );

          }

          if (cameraStream) {
            cameraStream.getTracks().forEach(
              track => track.stop()
            );
          }

          cameraStream =
            await navigator.mediaDevices.getUserMedia({

              video: {
                facingMode: {ideal: 'environment'},
                width: {ideal: 1280},
                height: {ideal: 720}
              },

              audio: false

            });

          video.srcObject = cameraStream;

          await video.play();

          cameraStatus('Camera connected successfully.');

        } catch(error) {

          cameraError(
            error.name + ': ' + error.message
          );

        }

      }

      function stopCamera() {

        if (cameraStream) {

          cameraStream.getTracks().forEach(
            track => track.stop()
          );

          cameraStream = null;

        }

        const video = document.getElementById('live_video');

        if (video) {
          video.srcObject = null;
        }

        cameraStatus('Camera stopped.');

      }

      function captureCamera() {

        const video = document.getElementById('live_video');

        if (!cameraStream || !video.videoWidth) {

          cameraError(
            'Start the camera and wait for the live video before capturing.'
          );

          return;

        }

        const canvas = document.createElement('canvas');

        canvas.width = video.videoWidth;
        canvas.height = video.videoHeight;

        const context = canvas.getContext('2d');

        context.drawImage(
          video,
          0,
          0,
          canvas.width,
          canvas.height
        );

        capturedImage = canvas.toDataURL(
          'image/jpeg',
          0.92
        );

        const image = document.getElementById('captured_image');

        image.src = capturedImage;
        image.style.display = 'block';

        cameraStatus('Photo captured successfully.');

        Shiny.setInputValue(
          'captured_photo',
          {
            image: capturedImage,
            width: canvas.width,
            height: canvas.height,
            timestamp: Date.now()
          },
          {priority: 'event'}
        );

      }

      // CAMERA BUTTONS

      document.addEventListener('click', function(event) {

        const button = event.target.closest('[data-camera-action]');

        if (!button) return;

        const action = button.dataset.cameraAction;

        if (action === 'start') startCamera();
        if (action === 'stop') stopCamera();
        if (action === 'capture') captureCamera();

        if (action === 'reference') {

          cameraMode = 'reference';

          cameraStatus(
            'Reference mode: click two known reference points.'
          );

        }

        if (action === 'boundary') {

          cameraMode = 'boundary';

          cameraStatus(
            'Boundary mode: click the land corners in order.'
          );

        }

        if (action === 'clear') {

          Shiny.setInputValue(
            'clear_land_points',
            Date.now(),
            {priority: 'event'}
          );

        }

      });

      // IMAGE POINT SELECTION

      document.addEventListener('click', function(event) {

        const image = event.target;

        if (!image || image.id !== 'captured_image') return;

        if (!capturedImage || !image.naturalWidth) return;

        const rect = image.getBoundingClientRect();

        const x = (
          event.clientX - rect.left
        ) * image.naturalWidth / rect.width;

        const y = (
          event.clientY - rect.top
        ) * image.naturalHeight / rect.height;

        Shiny.setInputValue(
          'land_point',
          {
            x: x,
            y: y,
            mode: cameraMode,
            nonce: Date.now()
          },
          {priority: 'event'}
        );

      });

      // VOICE ASSISTANT

      let recognition = null;

      function startVoiceInput() {

        const SpeechRecognition =
          window.SpeechRecognition ||
          window.webkitSpeechRecognition;

        if (!SpeechRecognition) {

          Shiny.setInputValue(
            'voice_status',
            'Voice recognition is not supported in this browser.'
          );

          return;

        }

        recognition = new SpeechRecognition();

        recognition.lang = 'en-IN';
        recognition.continuous = false;
        recognition.interimResults = false;

        recognition.onstart = function() {

          Shiny.setInputValue(
            'voice_status',
            'Listening... Speak your question.'
          );

        };

        recognition.onresult = function(event) {

          const transcript =
            event.results[0][0].transcript;

          Shiny.setInputValue(
            'voice_question',
            transcript,
            {priority: 'event'}
          );

          Shiny.setInputValue(
            'voice_status',
            'Voice question received. Press Send Message.'
          );

        };

        recognition.onerror = function(event) {

          Shiny.setInputValue(
            'voice_status',
            'Voice recognition error: ' + event.error
          );

        };

        recognition.start();

      }

      function speakReply(text) {

        if (!window.speechSynthesis) return;

        window.speechSynthesis.cancel();

        const utterance =
          new SpeechSynthesisUtterance(text);

        utterance.lang = 'en-IN';
        utterance.rate = 1;
        utterance.pitch = 1;

        window.speechSynthesis.speak(utterance);

      }

      document.addEventListener('click', function(event) {

        const button = event.target.closest('button');

        if (!button) return;

        if (button.id === 'voice_input') {
          startVoiceInput();
        }

        if (button.id === 'voice_stop') {

          if (recognition) recognition.stop();

          if (window.speechSynthesis) {
            window.speechSynthesis.cancel();
          }

        }

      });

      Shiny.addCustomMessageHandler(
        'speak-reply',
        function(message) {
          speakReply(message.text);
        }
      );

      // Read the selected file in the browser and resize it before previewing.
      // This avoids sending a very large base64 image back to the Shiny server.
      document.addEventListener('change', function(event) {
        const input = event.target;
        if (!input || input.id !== 'property_upload' || !input.files || !input.files[0]) return;
        const file = input.files[0];
        if (!/^image\\/(jpeg|png|webp)$/i.test(file.type)) {
          cameraError('Please select a JPG, PNG or WEBP image.');
          return;
        }
        const reader = new FileReader();
        reader.onload = function(loadEvent) {
          const sourceImage = new Image();
          sourceImage.onload = function() {
            const maxSide = 2000;
            const scale = Math.min(1, maxSide / Math.max(sourceImage.width, sourceImage.height));
            const canvas = document.createElement('canvas');
            canvas.width = Math.max(1, Math.round(sourceImage.width * scale));
            canvas.height = Math.max(1, Math.round(sourceImage.height * scale));
            const context = canvas.getContext('2d');
            context.drawImage(sourceImage, 0, 0, canvas.width, canvas.height);
            capturedImage = canvas.toDataURL('image/jpeg', 0.88);
            const image = document.getElementById('captured_image');
            image.onload = function() {
              image.style.display = 'block';
              cameraStatus('Uploaded image ready. Select two reference points, then land boundary points.');
            };
            image.src = capturedImage;
            cameraMode = 'reference';
            Shiny.setInputValue('captured_photo', {
              source: 'upload', width: canvas.width, height: canvas.height,
              name: file.name, timestamp: Date.now()
            }, {priority: 'event'});
          };
          sourceImage.onerror = function() { cameraError('The selected image could not be decoded.'); };
          sourceImage.src = loadEvent.target.result;
        };
        reader.onerror = function() { cameraError('Unable to read the selected image.'); };
        reader.readAsDataURL(file);
      });

      window.addEventListener(
        'beforeunload',
        stopCamera
      );

    "))
    
  ),
  
  # ============================================================
  # SIDEBAR
  # ============================================================
  
  div(
    id = "sidebar",
    
    div(
      class = "brand",
      "🏠 REALTY INSIGHT PRO"
    ),
    
    div(
      class = "brand-sub",
      "PROPERTY INTELLIGENCE SYSTEM"
    ),
    
    div(
      class = "nav-heading",
      "NAVIGATION"
    ),
    
    actionButton(
      "nav_dashboard",
      "◈  Command Center",
      class = "nav-button active"
    ),
    
    actionButton(
      "nav_performance",
      "▥  Model Performance",
      class = "nav-button"
    ),
    
    actionButton(
      "nav_prediction",
      "⌂  Property Prediction",
      class = "nav-button"
    ),
    
    actionButton(
      "nav_camera",
      "▣  Camera & Land",
      class = "nav-button"
    ),
    
    actionButton(
      "nav_ai",
      "✧  Realty AI Assistant",
      class = "nav-button"
    ),
    
    actionButton(
      "nav_data",
      "▤  Housing Dataset",
      class = "nav-button"
    ),
    
    div(
      class = "nav-heading",
      style = "margin-top:35px;",
      "SYSTEM STATUS"
    ),
    
    div(
      class = "system-pill",
      "● SYSTEM ONLINE"
    ),
    
    p(
      style = "color:#a5bdce;font-size:11px;margin-top:18px;",
      "REALTY INSIGHT PRO"
    )
    
  ),
  
  # ============================================================
  # MAIN CONTENT
  # ============================================================
  
  div(
    id = "main_area",
    
    tabsetPanel(
      id = "main_tabs",
      type = "hidden",
      
      # ========================================================
      # DASHBOARD
      # ========================================================
      
      tabPanel(
        "Dashboard",
        
        h2("Command Center"),
        
        p(
          class = "subtitle",
          "Live overview of property records, machine learning and real-estate analytics."
        ),
        
        div(
          class = "panel",
          
          span(
            class = "status-pill",
            "🟢 Workflow engine online"
          ),
          
          span(
            style = "color:#61778d;margin-left:12px;",
            "Housing dataset loaded"
          )
          
        ),
        
        fluidRow(
          
          column(
            3,
            
            div(
              class = "metric-card",
              
              div(
                class = "metric-label",
                "PROPERTIES"
              ),
              
              div(
                class = "metric-value",
                textOutput("total_properties")
              ),
              
              div(
                class = "metric-note",
                "Available records"
              )
              
            )
            
          ),
          
          column(
            3,
            
            div(
              class = "metric-card",
              
              div(
                class = "metric-label",
                "AVERAGE PRICE"
              ),
              
              div(
                class = "metric-value",
                textOutput("average_price")
              ),
              
              div(
                class = "metric-note",
                "Dataset average"
              )
              
            )
            
          ),
          
          column(
            3,
            
            div(
              class = "metric-card",
              
              div(
                class = "metric-label",
                "BEST MODEL R²"
              ),
              
              div(
                class = "metric-value",
                textOutput("best_r2")
              ),
              
              div(
                class = "metric-note",
                "Test data performance"
              )
              
            )
            
          ),
          
          column(
            3,
            
            div(
              class = "metric-card",
              
              div(
                class = "metric-label",
                "ML MODELS"
              ),
              
              div(
                class = "metric-value",
                "02"
              ),
              
              div(
                class = "metric-note",
                "Models trained"
              )
              
            )
            
          )
          
        ),
        
        div(
          class = "panel",
          
          h3("Analytics Overview"),
          
          fluidRow(
            
            column(
              3,
              div(
                class = "metric-card",
                h4("📊 Dataset"),
                p("Housing records")
              )
            ),
            
            column(
              3,
              div(
                class = "metric-card",
                h4("🧠 ML Engine"),
                p("Regression models")
              )
            ),
            
            column(
              3,
              div(
                class = "metric-card",
                h4("🏡 Valuation"),
                p("Property predictions")
              )
            ),
            
            column(
              3,
              div(
                class = "metric-card",
                h4("📷 Land Tool"),
                p("Camera measurement")
              )
            )
            
          )
          
        ),
        
        fluidRow(
          
          column(
            6,
            
            div(
              class = "panel",
              
              h3("House Price Distribution"),
              
              plotOutput(
                "price_hist",
                height = 280
              )
              
            )
            
          ),
          
          column(
            6,
            
            div(
              class = "panel",
              
              h3("Area vs House Price"),
              
              plotOutput(
                "area_plot",
                height = 280
              )
              
            )
            
          )
          
        )
        
      ),
      
      # ========================================================
      # MODEL PERFORMANCE
      # ========================================================
      
      tabPanel(
        "Performance",
        
        h2("Model Performance"),
        
        p(
          class = "subtitle",
          "Evaluate and compare the trained machine learning models."
        ),
        
        div(
          class = "panel",
          
          DTOutput("performance_table")
          
        ),
        
        div(
          class = "panel",
          
          h3("Model Comparison"),
          
          plotOutput(
            "model_plot",
            height = 350
          )
          
        ),
        
        div(
          class = "panel",
          
          h3("Random Forest Feature Importance"),
          
          plotOutput(
            "importance_plot",
            height = 400
          )
          
        )
        
      ),
      
      # ========================================================
      # PROPERTY PREDICTION
      # ========================================================
      
      tabPanel(
        "Prediction",
        
        h2("Property Prediction"),
        
        p(
          class = "subtitle",
          "Enter the property details to estimate its price."
        ),
        
        div(
          class = "panel",
          
          fluidRow(
            
            column(
              4,
              
              numericInput(
                "area",
                "Area (sq ft)",
                3000,
                min = 100
              )
              
            ),
            
            column(
              4,
              
              numericInput(
                "bedrooms",
                "Bedrooms",
                3,
                min = 1
              )
              
            ),
            
            column(
              4,
              
              numericInput(
                "bathrooms",
                "Bathrooms",
                2,
                min = 1
              )
              
            )
            
          ),
          
          fluidRow(
            
            column(
              4,
              
              numericInput(
                "stories",
                "Stories",
                2,
                min = 1
              )
              
            ),
            
            column(
              4,
              
              selectInput(
                "mainroad",
                "Main Road",
                choices = levels(housing$mainroad)
              )
              
            ),
            
            column(
              4,
              
              selectInput(
                "guestroom",
                "Guest Room",
                choices = levels(housing$guestroom)
              )
              
            )
            
          ),
          
          fluidRow(
            
            column(
              4,
              
              selectInput(
                "basement",
                "Basement",
                choices = levels(housing$basement)
              )
              
            ),
            
            column(
              4,
              
              selectInput(
                "hotwaterheating",
                "Hot Water Heating",
                choices = levels(housing$hotwaterheating)
              )
              
            ),
            
            column(
              4,
              
              selectInput(
                "airconditioning",
                "Air Conditioning",
                choices = levels(housing$airconditioning)
              )
              
            )
            
          ),
          
          fluidRow(
            
            column(
              4,
              
              numericInput(
                "parking",
                "Parking Spaces",
                1,
                min = 0
              )
              
            ),
            
            column(
              4,
              
              selectInput(
                "prefarea",
                "Preferred Area",
                choices = levels(housing$prefarea)
              )
              
            ),
            
            column(
              4,
              
              selectInput(
                "furnishingstatus",
                "Furnishing Status",
                choices = levels(housing$furnishingstatus)
              )
              
            )
            
          ),
          
          selectInput(
            "prediction_model",
            "Prediction Model",
            choices = c(
              "Random Forest",
              "Linear Regression"
            )
          ),
          
          actionButton(
            "predict_btn",
            "Calculate Property Price",
            class = "btn-primary"
          )
          
        ),
        
        div(
          class = "panel",
          
          h3("Estimated Property Value"),
          
          h2(
            textOutput("prediction_result")
          )
          
        )
        
      ),
      
      # ========================================================
      # CAMERA AND LAND MEASUREMENT
      # ========================================================
      
      tabPanel(
        "Camera",
        
        h2("Live Camera & Land Measurement"),
        
        p(
          class = "subtitle",
          "Upload an image or capture a photo, calibrate a known distance and estimate land area. Best results require a flat, near top-down image."
        ),
        
        div(
          class = "panel",
          
          h4("Upload a property / land image") ,
          p("Choose JPG, JPEG, PNG or WEBP. The uploaded image will appear below and can be clicked for reference and boundary points."),
          fileInput(
            "property_upload",
            "Choose property image",
            accept = c(".jpg", ".jpeg", ".png", ".webp", "image/jpeg", "image/png", "image/webp"),
            multiple = FALSE,
            buttonLabel = "Browse image",
            placeholder = "No image selected"
          ),
          p(style = "color:#9a5b18;font-size:12px;", "Tip: Upload a clear, top-down image of a flat plot where possible. A photo taken at an angle causes perspective distortion."),
          div(
            class = "camera-box",
            
            tags$video(
              id = "live_video",
              autoplay = NA,
              playsinline = NA,
              muted = NA
            )
            
          ),
          
          br(),
          
          fluidRow(
            
            column(
              4,
              
              tags$button(
                "▶ Start Camera",
                class = "btn btn-primary",
                `data-camera-action` = "start"
              )
              
            ),
            
            column(
              4,
              
              tags$button(
                "■ Stop Camera",
                class = "btn btn-danger",
                `data-camera-action` = "stop"
              )
              
            ),
            
            column(
              4,
              
              tags$button(
                "📷 Capture Image",
                class = "btn btn-primary",
                `data-camera-action` = "capture"
              )
              
            )
            
          ),
          
          br(),
          
          textOutput("camera_status"),
          
          textOutput("camera_error")
          
        ),
        
        div(
          class = "panel",
          
          h3("Captured Property Image"),
          
          tags$img(
            id = "captured_image",
            src = "",
            style = paste(
              "display:none;",
              "width:100%;",
              "max-height:550px;",
              "object-fit:contain;",
              "background:#101820;",
              "border-radius:12px;"
            ),
            alt = "Captured property image"
          ),
          
          br(),
          
          h4("Step 1: Reference Calibration"),
          
          p(
            "Select Reference Points and click two points on an object or distance whose real-world length is known."
          ),
          
          numericInput(
            "known_distance",
            "Known reference distance (metres)",
            10,
            min = 0.01
          ),
          
          tags$button(
            "Select Reference Points",
            class = "btn btn-primary",
            `data-camera-action` = "reference"
          ),
          
          br(),
          br(),
          
          h4("Step 2: Land Boundary"),
          
          p(
            "Select Boundary Points and click at least three boundary corners in order."
          ),
          
          tags$button(
            "Select Boundary Points",
            class = "btn btn-primary",
            `data-camera-action` = "boundary"
          ),
          
          br(),
          br(),
          
          actionButton(
            "undo_point",
            "Undo Last Point"
          ),
          
          tags$button(
            "Clear All Points",
            class = "btn btn-warning",
            `data-camera-action` = "clear"
          ),
          
          br(),
          br(),
          
          h4("Step 3: Calculate Area"),
          
          actionButton(
            "calculate_land",
            "Calculate Land Area",
            class = "btn-primary"
          ),
          
          br(),
          br(),
          
          verbatimTextOutput("land_result"),
          
          hr(),
          
          numericInput(
            "land_rate",
            "Land rate per square metre",
            1000,
            min = 0
          ),
          
          h3("Estimated Land Value"),
          
          h2(
            textOutput("land_value")
          ),
          actionButton(
            "use_land_area",
            "Use measured area in House Prediction (convert m² to sq ft)",
            class = "btn-primary"
          ),
          p(style = "color:#61778d;font-size:12px;", "This copies the measured plot area into the prediction form. Only use it if the dataset's area field should represent this same area; plot area and built-up floor area are not necessarily the same."),
          
          p(
            style = "color:#9a5b18;font-size:12px;",
            "Important: This is an approximate image-based estimate, not a certified land survey. Perspective distortion and camera angle can cause significant errors."
          )
          
        )
        
      ),
      
      # ========================================================
      # REALTY AI + VOICE ASSISTANT
      # ========================================================
      
      tabPanel(
        "AI",
        
        h2("Realty AI Assistant"),
        
        p(
          class = "subtitle",
          "Your AI assistant for property valuation, housing data, machine learning and real estate."
        ),
        
        div(
          class = "panel",
          
          uiOutput("groq_status"),
          
          br(),
          
          div(
            class = "chat-window",
            
            uiOutput("chat_messages")
            
          ),
          
          br(),
          
          textAreaInput(
            "chat_input",
            "Enter your question",
            rows = 3,
            placeholder = "Ask Realty AI anything about your property..."
          ),
          
          actionButton(
            "send_chat",
            "Send Message",
            class = "btn-primary"
          ),
          
          actionButton(
            "clear_chat",
            "Clear Chat"
          ),
          
          hr(),
          
          div(
            class = "voice-panel",
            
            div(
              class = "voice-icon",
              "🎙️"
            ),
            
            h3(
              style = "color:white;",
              "REALTY VOICE ASSISTANT"
            ),
            
            p(
              "Speak your question and listen to the AI response."
            ),
            
            actionButton(
              "voice_input",
              "🎙 Speak Question",
              class = "btn-primary"
            ),
            
            actionButton(
              "voice_stop",
              "■ Stop Voice"
            ),
            
            checkboxInput(
              "voice_reply",
              "Speak AI responses automatically",
              value = TRUE
            ),
            
            textOutput("voice_status")
            
          )
          
        )
        
      ),
      
      # ========================================================
      # DATASET
      # ========================================================
      
      tabPanel(
        "Data",
        
        h2("Housing Dataset"),
        
        p(
          class = "subtitle",
          "Explore the dataset used to train the prediction models."
        ),
        
        div(
          class = "panel",
          
          DTOutput("housing_table")
          
        )
        
      )
      
    )
    
  )
  
)

# ==============================================================
# 6. SERVER
# ==============================================================

server <- function(input, output, session) {
  
  # ------------------------------------------------------------
  # NAVIGATION
  # ------------------------------------------------------------
  
  observeEvent(
    input$nav_dashboard,
    {
      updateTabsetPanel(
        session,
        "main_tabs",
        selected = "Dashboard"
      )
    }
  )
  
  observeEvent(
    input$nav_performance,
    {
      updateTabsetPanel(
        session,
        "main_tabs",
        selected = "Performance"
      )
    }
  )
  
  observeEvent(
    input$nav_prediction,
    {
      updateTabsetPanel(
        session,
        "main_tabs",
        selected = "Prediction"
      )
    }
  )
  
  observeEvent(
    input$nav_camera,
    {
      updateTabsetPanel(
        session,
        "main_tabs",
        selected = "Camera"
      )
    }
  )
  
  observeEvent(
    input$nav_ai,
    {
      updateTabsetPanel(
        session,
        "main_tabs",
        selected = "AI"
      )
    }
  )
  
  observeEvent(
    input$nav_data,
    {
      updateTabsetPanel(
        session,
        "main_tabs",
        selected = "Data"
      )
    }
  )
  
  # ------------------------------------------------------------
  # DASHBOARD METRICS
  # ------------------------------------------------------------
  
  output$total_properties <- renderText({
    
    format(
      nrow(housing),
      big.mark = ","
    )
    
  })
  
  output$average_price <- renderText({
    
    format(
      round(mean(housing$price), 0),
      big.mark = ","
    )
    
  })
  
  output$best_r2 <- renderText({
    
    paste0(
      round(max(performance$R2) * 100, 1),
      "%"
    )
    
  })
  
  # ------------------------------------------------------------
  # DASHBOARD CHARTS
  # ------------------------------------------------------------
  
  output$price_hist <- renderPlot({
    
    ggplot(
      housing,
      aes(x = price)
    ) +
      
      geom_histogram(
        bins = 30,
        fill = "#0aa0ad",
        color = "white"
      ) +
      
      labs(
        x = "House Price",
        y = "Number of Properties"
      ) +
      
      theme_minimal(base_size = 13)
    
  })
  
  output$area_plot <- renderPlot({
    
    ggplot(
      housing,
      aes(
        x = area,
        y = price
      )
    ) +
      
      geom_point(
        color = "#0aa0ad",
        alpha = .7
      ) +
      
      geom_smooth(
        method = "lm",
        se = FALSE,
        color = "#e6a23c"
      ) +
      
      labs(
        x = "Area",
        y = "House Price"
      ) +
      
      theme_minimal(base_size = 13)
    
  })
  
  # ------------------------------------------------------------
  # MODEL PERFORMANCE
  # ------------------------------------------------------------
  
  output$performance_table <- renderDT({
    
    datatable(
      performance,
      rownames = FALSE,
      options = list(
        pageLength = 5,
        searching = FALSE
      )
    )
    
  })
  
  output$model_plot <- renderPlot({
    
    performance_long <- data.frame(
      
      Model = rep(
        performance$Model,
        times = 3
      ),
      
      Metric = rep(
        c("MAE", "RMSE", "R2"),
        each = nrow(performance)
      ),
      
      Value = c(
        performance$MAE,
        performance$RMSE,
        performance$R2
      )
      
    )
    
    ggplot(
      performance_long,
      aes(
        x = Model,
        y = Value,
        fill = Model
      )
    ) +
      
      geom_col() +
      
      facet_wrap(
        ~Metric,
        scales = "free_y"
      ) +
      
      scale_fill_manual(
        values = c(
          "#0aa0ad",
          "#e6a23c"
        )
      ) +
      
      theme_minimal(base_size = 12) +
      
      theme(
        legend.position = "none"
      )
    
  })
  
  output$importance_plot <- renderPlot({
    
    importance_data <- as.data.frame(
      randomForest::importance(rf_model)
    )
    
    importance_data$Feature <- rownames(
      importance_data
    )
    
    importance_data <- importance_data %>%
      arrange(desc(IncNodePurity)) %>%
      slice_head(n = 12)
    
    ggplot(
      importance_data,
      aes(
        x = reorder(Feature, IncNodePurity),
        y = IncNodePurity
      )
    ) +
      
      geom_col(
        fill = "#0aa0ad"
      ) +
      
      coord_flip() +
      
      labs(
        x = "",
        y = "Importance"
      ) +
      
      theme_minimal()
    
  })
  
  # ------------------------------------------------------------
  # PROPERTY PREDICTION
  # ------------------------------------------------------------
  
  prediction_value <- eventReactive(
    input$predict_btn,
    {
      
      values <- list(
        
        area = input$area,
        bedrooms = input$bedrooms,
        bathrooms = input$bathrooms,
        stories = input$stories,
        
        mainroad = input$mainroad,
        guestroom = input$guestroom,
        basement = input$basement,
        
        hotwaterheating = input$hotwaterheating,
        airconditioning = input$airconditioning,
        
        parking = input$parking,
        prefarea = input$prefarea,
        furnishingstatus = input$furnishingstatus
        
      )
      
      predict_property(
        values,
        input$prediction_model
      )
      
    }
  )
  
  output$prediction_result <- renderText({
    
    req(prediction_value())
    
    paste(
      "Estimated price:",
      format(
        round(prediction_value(), 0),
        big.mark = ","
      ),
      "dataset price units"
    )
    
  })
  
  # ------------------------------------------------------------
  # CAMERA STATUS
  # ------------------------------------------------------------
  
  output$camera_status <- renderText({
    
    req(input$camera_status)
    
    input$camera_status
    
  })
  
  output$camera_error <- renderText({
    
    req(input$camera_error)
    
    paste(
      "Camera error:",
      input$camera_error
    )
    
  })
  
  # Store the captured photo information in the Shiny session.
  captured_photo <- reactiveVal(NULL)
  
  observeEvent(input$captured_photo, {
    
    captured_photo(
      input$captured_photo
    )
    
  })
  
  # Accept uploaded images and load them into the same click-to-measure canvas.
  observeEvent(input$property_upload, {
    req(input$property_upload$datapath)
    upload <- input$property_upload
    mime <- tolower(upload$type)
    allowed <- c("image/jpeg", "image/png", "image/webp")
    validate(need(mime %in% allowed, "Please upload a JPG, PNG or WEBP image."))
    validate(need(file.exists(upload$datapath), "The uploaded image could not be read."))
    reference_points(data.frame(x = numeric(), y = numeric()))
    boundary_points(data.frame(x = numeric(), y = numeric()))
    showNotification("Image received. The browser preview is being prepared; click two reference points to calibrate it.", type = "message")
  }, ignoreInit = TRUE)
  
  # ------------------------------------------------------------
  # LAND POINTS
  # ------------------------------------------------------------
  
  reference_points <- reactiveVal(
    data.frame(
      x = numeric(),
      y = numeric()
    )
  )
  
  boundary_points <- reactiveVal(
    data.frame(
      x = numeric(),
      y = numeric()
    )
  )
  
  observeEvent(input$land_point, {
    
    point <- input$land_point
    
    if (
      is.null(point$x) ||
      is.null(point$y)
    ) {
      return()
    }
    
    new_point <- data.frame(
      x = as.numeric(point$x),
      y = as.numeric(point$y)
    )
    
    if (
      identical(
        point$mode,
        "reference"
      )
    ) {
      
      current <- reference_points()
      
      if (nrow(current) < 2) {
        
        reference_points(
          rbind(
            current,
            new_point
          )
        )
        
      }
      
    } else {
      
      current <- boundary_points()
      
      boundary_points(
        rbind(
          current,
          new_point
        )
      )
      
    }
    
  })
  
  observeEvent(input$clear_land_points, {
    
    reference_points(
      data.frame(
        x = numeric(),
        y = numeric()
      )
    )
    
    boundary_points(
      data.frame(
        x = numeric(),
        y = numeric()
      )
    )
    
  })
  
  observeEvent(input$undo_point, {
    
    boundary <- boundary_points()
    reference <- reference_points()
    
    if (nrow(boundary) > 0) {
      
      boundary_points(
        boundary[
          -nrow(boundary),
          ,
          drop = FALSE
        ]
      )
      
    } else if (nrow(reference) > 0) {
      
      reference_points(
        reference[
          -nrow(reference),
          ,
          drop = FALSE
        ]
      )
      
    }
    
  })
  
  # ------------------------------------------------------------
  # LAND AREA CALCULATION
  # ------------------------------------------------------------
  
  calculate_polygon_area <- function(points) {
    
    if (nrow(points) < 3) {
      return(NA_real_)
    }
    
    x <- points$x
    y <- points$y
    
    n <- length(x)
    
    next_index <- c(
      2:n,
      1
    )
    
    abs(
      sum(
        x * y[next_index] -
          y * x[next_index]
      )
    ) / 2
    
  }
  
  land_area <- eventReactive(
    input$calculate_land,
    {
      
      reference <- reference_points()
      boundary <- boundary_points()
      
      validate(
        
        need(
          !is.null(captured_photo()),
          "Capture a photograph first."
        ),
        
        need(
          nrow(reference) == 2,
          "Select exactly two reference points."
        ),
        
        need(
          nrow(boundary) >= 3,
          "Select at least three boundary points."
        ),
        
        need(
          input$known_distance > 0,
          "Enter a valid reference distance."
        )
        
      )
      
      reference_pixels <- sqrt(
        
        (reference$x[2] - reference$x[1])^2 +
          (reference$y[2] - reference$y[1])^2
        
      )
      
      validate(
        need(
          reference_pixels > 0,
          "Reference points must be different."
        )
      )
      
      scale_factor <- input$known_distance /
        reference_pixels
      
      pixel_area <- calculate_polygon_area(
        boundary
      )
      
      pixel_area * scale_factor^2
      
    }
  )
  
  output$land_result <- renderText({
    
    req(land_area())
    
    paste(
      "Approximate land area:",
      round(land_area(), 2),
      "square metres"
    )
    
  })
  
  output$land_value <- renderText({
    
    req(land_area())
    
    value <- land_area() * input$land_rate
    
    paste(
      "Estimated land value:",
      format(
        round(value, 2),
        big.mark = ","
      )
    )
    
  })
  
  observeEvent(input$use_land_area, {
    area_m2 <- land_area()
    req(is.finite(area_m2), area_m2 > 0)
    area_sqft <- area_m2 * 10.7639104167
    updateNumericInput(session, "area", value = round(area_sqft, 0))
    updateTabsetPanel(session, "main_tabs", selected = "Prediction")
    showNotification(
      paste0("Copied ", round(area_m2, 2), " m² (", round(area_sqft, 0), " sq ft) to Property Prediction."),
      type = "message", duration = 7
    )
  })
  
  # ------------------------------------------------------------
  # HOUSING DATA TABLE
  # ------------------------------------------------------------
  
  output$housing_table <- renderDT({
    
    datatable(
      housing,
      options = list(
        pageLength = 10,
        scrollX = TRUE
      )
    )
    
  })
  
  # ============================================================
  # GROQ AI CHATBOT
  # ============================================================
  
  chat_history <- reactiveVal(list())
  
  output$groq_status <- renderUI({
    
    api_key <- Sys.getenv("GROQ_API_KEY")
    
    if (nzchar(api_key)) {
      
      div(
        class = "status-pill",
        "● Groq AI connected"
      )
      
    } else {
      
      div(
        style = "color:#b45309;font-weight:700;",
        "Groq API key is missing. Configure GROQ_API_KEY."
      )
      
    }
    
  })
  
  # ------------------------------------------------------------
  # DISPLAY CHAT MESSAGES
  # ------------------------------------------------------------
  
  output$chat_messages <- renderUI({
    
    history <- chat_history()
    
    if (length(history) == 0) {
      
      return(
        div(
          class = "chat-ai",
          
          strong("REALTY AI"),
          
          p(
            "Hello! I am Realty AI. Ask me about property valuation, house prices, machine learning or your dataset."
          )
          
        )
      )
      
    }
    
    tagList(
      
      lapply(
        history,
        function(item) {
          
          if (item$role == "user") {
            
            div(
              class = "chat-user",
              
              strong("YOU"),
              
              p(item$content)
              
            )
            
          } else {
            
            formatted_answer <- commonmark::markdown_html(
              item$content
            )
            
            div(
              class = "chat-ai",
              
              strong("REALTY AI"),
              
              HTML(formatted_answer)
              
            )
            
          }
          
        }
      )
      
    )
    
  })
  
  observeEvent(input$clear_chat, {
    
    chat_history(list())
    
  })
  
  # ------------------------------------------------------------
  # VOICE INPUT
  # ------------------------------------------------------------
  
  observeEvent(input$voice_question, {
    
    updateTextAreaInput(
      session,
      "chat_input",
      value = input$voice_question
    )
    
  })
  
  output$voice_status <- renderText({
    
    req(input$voice_status)
    
    input$voice_status
    
  })
  
  # ------------------------------------------------------------
  # SEND GROQ MESSAGE
  # ------------------------------------------------------------
  
  observeEvent(input$send_chat, {
    
    question <- trimws(
      input$chat_input
    )
    
    if (!nzchar(question)) {
      return()
    }
    
    api_key <- trimws(
      Sys.getenv("GROQ_API_KEY")
    )
    
    if (!nzchar(api_key)) {
      
      showNotification(
        "GROQ_API_KEY is missing. Configure it in your server environment.",
        type = "error",
        duration = 8
      )
      
      return()
      
    }
    
    # Prevent accidental repeated submissions.
    if (isTRUE(isolate(chat_history()$busy))) {
      return()
    }
    
    old_history <- chat_history()
    
    new_history <- c(
      old_history,
      list(
        list(
          role = "user",
          content = question
        )
      )
    )
    
    chat_history(new_history)
    
    updateTextAreaInput(
      session,
      "chat_input",
      value = ""
    )
    
    showNotification(
      "Realty AI is preparing your answer...",
      type = "message",
      duration = 2
    )
    
    recent_history <- tail(
      new_history,
      10
    )
    
    messages <- c(
      
      list(
        list(
          role = "system",
          
          content = paste(
            "You are Realty AI, the intelligent assistant of REALTY INSIGHT PRO.",
            "Help users understand property prices, house-price prediction,",
            "Linear Regression, Random Forest, data analysis and real-estate concepts.",
            "Use clear headings, numbered steps and tables when helpful.",
            "Do not invent dataset results.",
            "The dataset does not identify a currency, so do not assume one.",
            "Do not describe model predictions as guaranteed market prices.",
            "Camera land measurements are approximate and not legal surveys."
          )
          
        )
      ),
      
      lapply(
        recent_history,
        function(item) {
          
          list(
            role = item$role,
            content = item$content
          )
          
        }
      )
      
    )
    
    answer <- tryCatch({
      
      response <- request(GROQ_URL) %>%
        
        req_headers(
          Authorization = paste(
            "Bearer",
            api_key
          ),
          `Content-Type` = "application/json"
        ) %>%
        
        req_body_json(
          list(
            model = GROQ_MODEL,
            messages = messages,
            temperature = 0.3,
            max_tokens = 800
          )
        ) %>%
        
        req_timeout(45) %>%
        
        req_error(
          is_error = function(resp) FALSE
        ) %>%
        
        req_perform()
      
      status <- resp_status(response)
      
      body <- resp_body_json(
        response,
        simplifyVector = FALSE
      )
      
      if (status < 200 || status >= 300) {
        
        error_message <- tryCatch(
          body$error$message,
          error = function(e) {
            "Unknown Groq API error"
          }
        )
        
        stop(
          paste(
            "Groq API error:",
            error_message,
            "HTTP",
            status
          )
        )
        
      }
      
      content <- body$choices[[1]]$message$content
      
      if (
        is.null(content) ||
        !nzchar(content)
      ) {
        stop("Groq returned an empty response.")
      }
      
      content
      
    }, error = function(e) {
      
      paste(
        "Unable to get a Groq response:",
        conditionMessage(e)
      )
      
    })
    
    chat_history(
      c(
        chat_history(),
        list(
          list(
            role = "assistant",
            content = answer
          )
        )
      )
    )
    
    # ----------------------------------------------------------
    # AUTOMATIC VOICE RESPONSE
    # ----------------------------------------------------------
    
    if (isTRUE(input$voice_reply)) {
      
      # Remove common Markdown symbols before speaking.
      spoken_answer <- gsub(
        "[#*_`]",
        "",
        answer
      )
      
      session$sendCustomMessage(
        "speak-reply",
        list(
          text = spoken_answer
        )
      )
      
    }
    
  })
  
}

# ==============================================================
# 7. START APPLICATION
# ==============================================================

shinyApp(
  ui = ui,
  server = server
)
