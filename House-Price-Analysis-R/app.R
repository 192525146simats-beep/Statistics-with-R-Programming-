
# ============================================================
# HOUSE PRICE ANALYSIS AND PREDICTION USING R
# Complete R Shiny Capstone Application
# ============================================================

packages <- c(
  "shiny", "ggplot2", "dplyr",
  "DT", "bslib", "randomForest"
)

for (p in packages) {
  if (!requireNamespace(p, quietly = TRUE)) {
    install.packages(p, repos = "https://cloud.r-project.org")
  }
}

library(shiny)
library(ggplot2)
library(dplyr)
library(DT)
library(bslib)
library(randomForest)

# ---------------- DATASET ----------------

dataset_url <- paste0(
  "https://raw.githubusercontent.com/",
  "shahndaa/Housing-prices/main/Housing.csv"
)

if (!file.exists("Housing.csv")) {
  try(
    download.file(
      dataset_url,
      "Housing.csv",
      mode = "wb",
      quiet = TRUE
    ),
    silent = TRUE
  )
}

if (!file.exists("Housing.csv")) {
  stop("Housing.csv not found. Place Housing.csv beside app.R.")
}

house <- read.csv("Housing.csv")

house <- house %>%
  mutate(across(where(is.character), as.factor)) %>%
  na.omit()

# ---------------- TRAIN MODELS ----------------

set.seed(123)

train_ids <- sample(
  seq_len(nrow(house)),
  floor(0.8 * nrow(house))
)

train <- house[train_ids, ]
test <- house[-train_ids, ]

linear_model <- lm(price ~ ., data = train)

linear_predictions <- predict(
  linear_model,
  newdata = test
)

MAE <- mean(abs(test$price - linear_predictions))
RMSE <- sqrt(mean((test$price - linear_predictions)^2))

R2 <- 1 - sum((test$price - linear_predictions)^2) /
  sum((test$price - mean(test$price))^2)

# Random Forest
rf_model <- randomForest(
  price ~ .,
  data = train,
  ntree = 150,
  importance = TRUE
)

rf_predictions <- predict(rf_model, newdata = test)

rf_MAE <- mean(abs(test$price - rf_predictions))
rf_RMSE <- sqrt(mean((test$price - rf_predictions)^2))

rf_R2 <- 1 - sum((test$price - rf_predictions)^2) /
  sum((test$price - mean(test$price))^2)

# ---------------- CUSTOM CSS ----------------

custom_css <- "
body {
  background: #080f20;
  color: #e8f0ff;
  font-family: 'Segoe UI', sans-serif;
}

.navbar {
  background: #101d36 !important;
}

.navbar-brand {
  color: #48d9ff !important;
  font-weight: bold;
}

.card {
  background: #13213b;
  color: white;
  border: 1px solid #253e65;
  border-radius: 15px;
  padding: 18px;
  margin-bottom: 18px;
  transition: all .3s ease;
}

.card:hover {
  transform: translateY(-4px);
  border-color: #39cfff;
  box-shadow: 0 8px 25px #001d42;
}

.metric {
  font-size: 27px;
  color: #49d9ff;
  font-weight: bold;
}

.metric-label {
  color: #b5c8e8;
}

h2, h3 {
  color: #51d8ff;
}

.btn-primary {
  background: #087fce;
  border: none;
  border-radius: 9px;
}

.form-control, .selectize-input {
  background: #172945 !important;
  color: white !important;
  border: 1px solid #3b587d !important;
}

table {
  color: white !important;
}

.nav-tabs > li > a {
  color: #a9dfff;
}
"

# ---------------- UI ----------------

ui <- navbarPage(
  title = "REALTY AI | R",
  theme = bs_theme(
    version = 5,
    bootswatch = "cyborg",
    primary = "#08a9e8"
  ),

  header = tags$head(
    tags$style(HTML(custom_css)),
    tags$script(HTML("
      function captureProperty() {
        document.getElementById('propertyCamera').click();
      }

      document.addEventListener('change', function(e) {
        if(e.target && e.target.id === 'propertyCamera') {
          const file = e.target.files[0];
          if(!file) return;
          const reader = new FileReader();
          reader.onload = function(event) {
            Shiny.setInputValue('camera_image',
              event.target.result, {priority: 'event'});
          };
          reader.readAsDataURL(file);
        }
      });
    "))
  ),

  # ================= DASHBOARD =================

  tabPanel(
    "Dashboard",

    fluidPage(
      br(),
      h2("HOUSE PRICE ANALYTICS DASHBOARD"),
      p("Real Estate Data Analysis | R Programming | Machine Learning"),

      fluidRow(
        column(3, div(class="card",
          div(class="metric", nrow(house)),
          div(class="metric-label", "Total Properties")
        )),
        column(3, div(class="card",
          div(class="metric", round(mean(house$price), 0)),
          div(class="metric-label", "Average House Price")
        )),
        column(3, div(class="card",
          div(class="metric", round(mean(house$area), 0)),
          div(class="metric-label", "Average Area (sq ft)")
        )),
        column(3, div(class="card",
          div(class="metric", ncol(house)),
          div(class="metric-label", "Dataset Columns")
        ))
      ),

      fluidRow(
        column(6, div(class="card",
          h3("House Price Distribution"),
          plotOutput("price_plot", height="300px")
        )),
        column(6, div(class="card",
          h3("Area vs Price"),
          plotOutput("area_plot", height="300px")
        ))
      ),

      fluidRow(
        column(6, div(class="card",
          h3("Bedroom Distribution"),
          plotOutput("bedroom_plot", height="300px")
        )),
        column(6, div(class="card",
          h3("Price by Furnishing Status"),
          plotOutput("furnishing_plot", height="300px")
        ))
      ),

      div(class="card",
        h3("Dataset Preview"),
        DTOutput("dataset_table")
      )
    )
  ),

  # ================= MODEL PERFORMANCE =================

  tabPanel(
    "Model Performance",

    fluidPage(
      br(),
      h2("MACHINE LEARNING PERFORMANCE"),

      fluidRow(
        column(4, div(class="card",
          h3("Linear Regression"),
          div(class="metric", round(R2, 4)),
          "R-Squared",
          hr(),
          paste("MAE:", round(MAE)),
          br(),
          paste("RMSE:", round(RMSE))
        )),

        column(4, div(class="card",
          h3("Random Forest"),
          div(class="metric", round(rf_R2, 4)),
          "R-Squared",
          hr(),
          paste("MAE:", round(rf_MAE)),
          br(),
          paste("RMSE:", round(rf_RMSE))
        )),

        column(4, div(class="card",
          h3("Training Information"),
          div(class="metric", nrow(train)),
          "Training Records",
          hr(),
          paste("Testing records:", nrow(test)),
          br(),
          "Train/Test: 80/20"
        ))
      ),

      div(class="card",
        h3("Model Comparison"),
        plotOutput("model_comparison", height="320px")
      ),

      div(class="card",
        h3("Actual vs Predicted Price"),
        plotOutput("prediction_plot", height="350px")
      ),

      div(class="card",
        h3("Random Forest Feature Importance"),
        plotOutput("importance_plot", height="350px")
      ),

      div(class="card",
        h3("Prediction Results"),
        DTOutput("prediction_table")
      )
    )
  ),

  # ================= MANUAL PREDICTION =================

  tabPanel(
    "Manual Prediction",

    fluidPage(
      br(),
      h2("PROPERTY PRICE ESTIMATOR"),
      p("Enter the property details to estimate its purchase value."),

      sidebarLayout(
        sidebarPanel(
          class = "card",

          numericInput("area", "Land / Property Area (sq ft)",
                       5000, min=500, max=50000),

          numericInput("bedrooms", "Bedrooms", 3, min=1, max=10),

          numericInput("bathrooms", "Bathrooms", 2, min=1, max=10),

          numericInput("stories", "Stories", 2, min=1, max=5),

          numericInput("parking", "Parking Spaces", 1, min=0, max=5),

          selectInput("mainroad", "Main Road",
                      c("yes", "no")),

          selectInput("guestroom", "Guest Room",
                      c("no", "yes")),

          selectInput("basement", "Basement",
                      c("no", "yes")),

          selectInput("hotwaterheating", "Hot Water Heating",
                      c("no", "yes")),

          selectInput("airconditioning", "Air Conditioning",
                      c("yes", "no")),

          selectInput("prefarea", "Preferred Area",
                      c("yes", "no")),

          selectInput("furnishingstatus", "Furnishing Status",
                      c("semi-furnished",
                        "furnished",
                        "unfurnished")),

          actionButton(
            "predict_button",
            "ESTIMATE PROPERTY VALUE",
            class="btn-primary"
          )
        ),

        mainPanel(
          div(class="card",
            h3("Estimated Purchase Price"),
            uiOutput("manual_result")
          ),

          div(class="card",
            h3("Estimated Monthly Rent"),
            uiOutput("rent_result")
          ),

          div(class="card",
            h3("Property Details"),
            tableOutput("manual_details")
          )
        )
      )
    )
  ),

  # ================= CAMERA =================

  tabPanel(
    "Camera & Land",

    fluidPage(
      br(),
      h2("PROPERTY CAMERA & LAND ESTIMATION"),

      div(class="card",
        h3("Capture Property Image"),

        tags$input(
          id="propertyCamera",
          type="file",
          accept="image/*",
          capture="environment",
          style="display:none"
        ),

        actionButton(
          "open_camera",
          "OPEN CAMERA",
          class="btn-primary"
        ),

        br(), br(),
        uiOutput("camera_preview")
      ),

      div(class="card",
        h3("Land Measurement Calculator"),

        p("Enter measured land dimensions or use a known reference measurement."),

        numericInput("land_length",
                     "Land Length (feet)", 60, min=1),

        numericInput("land_width",
                     "Land Width (feet)", 40, min=1),

        numericInput("known_length",
                     "Reference Length (feet)", 0,
                     min=0),

        actionButton(
          "measure_button",
          "CALCULATE LAND AREA",
          class="btn-primary"
        ),

        br(), br(),
        uiOutput("land_result")
      )
    )
  ),

  # ================= GUIDE =================

  tabPanel(
    "Guide",

    fluidPage(
      br(),
      h2("PROJECT GUIDE & METHODOLOGY"),

      div(class="card",
        h3("Project Overview"),
        p("House Price Analysis and Prediction Using R"),
        p("This project applies data analytics and machine learning to residential property data.")
      ),

      div(class="card",
        h3("Module 1: Real Estate Data Preparation"),
        p("Importing Housing.csv, checking missing values, data types, duplicate records and encoding categorical variables.")
      ),

      div(class="card",
        h3("Module 2: Property EDA"),
        p("Exploring property area, price, bedrooms, bathrooms, parking and furnishing status.")
      ),

      div(class="card",
        h3("Module 3: Price Visualization & Correlation"),
        p("Visualizing house price distributions, property area relationships and feature importance.")
      ),

      div(class="card",
        h3("Module 4: House Price Regression"),
        p("Training Linear Regression and Random Forest models and evaluating their performance with R-squared, MAE and RMSE.")
      ),

      div(class="card",
        h3("How to Use"),
        tags$ol(
          tags$li("Open the Dashboard to explore the housing dataset."),
          tags$li("Open Model Performance to compare trained models."),
          tags$li("Use Manual Prediction to estimate a property price."),
          tags$li("Use Camera & Land to capture an image and calculate area from dimensions."),
          tags$li("Use the Guide to understand the four modules.")
        )
      ),

      div(class="card",
        h3("Technology Used"),
        p("R Programming | R Shiny | ggplot2 | Random Forest | Regression | Data Visualization")
      )
    )
  )
)

# ---------------- SERVER ----------------

server <- function(input, output, session) {

  output$price_plot <- renderPlot({
    ggplot(house, aes(price)) +
      geom_histogram(bins=30, fill="#00bfff",
                     color="white") +
      theme_minimal() +
      labs(x="Price", y="Frequency")
  })

  output$area_plot <- renderPlot({
    ggplot(house, aes(area, price)) +
      geom_point(color="#00bfff", alpha=.7) +
      geom_smooth(method="lm", color="red") +
      theme_minimal()
  })

  output$bedroom_plot <- renderPlot({
    ggplot(house, aes(factor(bedrooms))) +
      geom_bar(fill="#18c99a") +
      theme_minimal() +
      labs(x="Bedrooms", y="Properties")
  })

  output$furnishing_plot <- renderPlot({
    ggplot(house, aes(furnishingstatus, price,
                      fill=furnishingstatus)) +
      geom_boxplot() +
      theme_minimal() +
      guides(fill="none") +
      labs(x="Furnishing", y="Price")
  })

  output$dataset_table <- renderDT({
    datatable(head(house, 100),
              options=list(pageLength=5, scrollX=TRUE))
  })

  output$model_comparison <- renderPlot({
    metrics <- data.frame(
      Model=c("Linear Regression", "Random Forest"),
      R2=c(R2, rf_R2),
      MAE=c(MAE, rf_MAE),
      RMSE=c(RMSE, rf_RMSE)
    )

    ggplot(metrics, aes(Model, R2, fill=Model)) +
      geom_col(width=.5) +
      theme_minimal() +
      labs(title="Model R-squared Comparison",
           y="R-squared", x="")
  })

  output$prediction_plot <- renderPlot({
    results <- data.frame(
      Actual=test$price,
      Predicted=rf_predictions
    )

    ggplot(results, aes(Actual, Predicted)) +
      geom_point(color="#00bfff", alpha=.7) +
      geom_abline(slope=1, intercept=0,
                  color="red", linewidth=1) +
      theme_minimal() +
      labs(x="Actual Price", y="Predicted Price")
  })

  output$importance_plot <- renderPlot({
    varImpPlot(rf_model, main="Feature Importance")
  })

  output$prediction_table <- renderDT({
    datatable(
      data.frame(
        Actual=round(test$price),
        Predicted=round(rf_predictions),
        Error=round(abs(test$price-rf_predictions))
      ),
      options=list(pageLength=8)
    )
  })

  # Manual prediction
  manual_data <- eventReactive(input$predict_button, {

    new_house <- data.frame(
      area=input$area,
      bedrooms=input$bedrooms,
      bathrooms=input$bathrooms,
      stories=input$stories,
      mainroad=input$mainroad,
      guestroom=input$guestroom,
      basement=input$basement,
      hotwaterheating=input$hotwaterheating,
      airconditioning=input$airconditioning,
      parking=input$parking,
      prefarea=input$prefarea,
      furnishingstatus=input$furnishingstatus
    )

    # Match training factor levels
    for (nm in names(train)) {
      if (is.factor(train[[nm]])) {
        new_house[[nm]] <- factor(
          new_house[[nm]],
          levels=levels(train[[nm]])
        )
      }
    }

    prediction <- predict(rf_model, newdata=new_house)

    list(
      data=new_house,
      price=as.numeric(prediction)
    )
  })

  output$manual_result <- renderUI({
    req(manual_data())
    div(class="metric",
        format(round(manual_data()$price, 0),
               big.mark=","))
  })

  output$rent_result <- renderUI({
    req(manual_data())
    div(
      class="metric",
      format(round(manual_data()$price * 0.004, 0),
             big.mark=",")
    )
  })

  output$manual_details <- renderTable({
    req(manual_data())
    manual_data()$data
  })

  # Camera
  observeEvent(input$open_camera, {
    runjs <- paste0(
      "document.getElementById('propertyCamera').click();"
    )
    session$sendCustomMessage("camera", runjs)
  })

  output$camera_preview <- renderUI({
    req(input$camera_image)
    tags$img(
      src=input$camera_image,
      style="max-width:100%;border-radius:15px;"
    )
  })

  # Land measurement
  land <- eventReactive(input$measure_button, {
    input$land_length * input$land_width
  })

  output$land_result <- renderUI({
    req(land())
    div(
      class="metric",
      paste(format(land(), big.mark=","),
            "sq ft")
    )
  })
}

shinyApp(ui=ui, server=server)
