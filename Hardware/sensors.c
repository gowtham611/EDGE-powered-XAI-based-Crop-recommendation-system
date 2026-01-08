#include <WiFi.h>
#include <WebServer.h>
#include <ArduinoJson.h>
#include <DHT.h>
#include <ModbusMaster.h>
#include <SPIFFS.h>
#include <FS.h>

// Sensor Pins
#define DHT_PIN 5
#define MOISTURE_PIN 34
#define NPK_RE_PIN 4
#define NPK_DE_PIN 4
#define PH_RX_PIN 26
#define PH_TX_PIN 27

// Sensor Configuration
#define DHT_TYPE DHT11
DHT dht(DHT_PIN, DHT_TYPE);

// NPK Sensor (Modbus RTU)
#define NPK_SLAVE_ID 0x01
#define NPK_REG_N 0x001E
#define NPK_REG_P 0x001F  
#define NPK_REG_K 0x0020
ModbusMaster npkNode;

// Moisture calibration values
const int dryValue = 3500;   
const int wetValue = 1200;   

// AP credentials
const char* ssid = "AgriSensor_IoT";
const char* password = "agri2025";

WebServer server(80);

// Global variables
bool spiffsInitialized = false;

// Sensor data structure
struct SensorData {
  float ph;
  float temperature;
  float humidity;
  float moisture;
  int nitrogen;
  int phosphorus;
  int potassium;
  unsigned long timestamp;
};

SensorData currentData;
SensorData averageData;
unsigned long lastReading = 0;
const unsigned long readingInterval = 10000; // 10 seconds for both reading and logging
const int averagingPeriod = 5;
SensorData readings[5];
int readingIndex = 0;

void setup() {
  Serial.begin(115200);
  delay(2000);
  
  // Initialize SPIFFS first
  if (SPIFFS.begin(true)) {
    spiffsInitialized = true;
    Serial.println("SPIFFS initialized");
    
    if (!SPIFFS.exists("/sensor_data.csv")) {
      createCSVHeader();
    }
  } else {
    Serial.println("SPIFFS initialization failed");
  }
  
  // Initialize DHT11 sensor
  dht.begin();
  
  // Initialize pH sensor on Serial2
  Serial2.begin(9600, SERIAL_8N1, PH_RX_PIN, PH_TX_PIN);
  Serial.println("pH sensor initialized on Serial2");
  
  // NPK sensor setup
  pinMode(NPK_RE_PIN, OUTPUT);
  digitalWrite(NPK_RE_PIN, LOW);
  
  Serial1.begin(9600, SERIAL_8N1, 16, 17);
  npkNode.begin(NPK_SLAVE_ID, Serial1);
  npkNode.preTransmission(preTransmission);
  npkNode.postTransmission(postTransmission);
  Serial.println("NPK sensor initialized with ModbusMaster");
  
  // Create WiFi AP
  WiFi.mode(WIFI_AP);
  delay(100);
  bool apResult = WiFi.softAP(ssid, password);
  
  if(apResult) {
    IPAddress IP = WiFi.softAPIP();
    Serial.print("AP IP address: ");
    Serial.println(IP);
  } else {
    Serial.println("AP Creation Failed");
  }
  
  // Setup web server routes
  server.on("/", handleRoot);
  server.on("/sensors", HTTP_GET, handleSensorData);
  server.on("/average", HTTP_GET, handleAverageData);
  server.on("/calibrate", HTTP_POST, handleCalibration);
  server.on("/download", HTTP_GET, handleDownloadCSV);
  
  server.begin();
  Serial.println("Agricultural IoT server started");
}

void loop() {
  server.handleClient();
  
  // Read sensors and log CSV every 10 seconds
  if (millis() - lastReading > readingInterval) {
    readSensors();
    logSensorDataToCSV();
    calculateAverage();
    lastReading = millis();
    
    // Print readings to serial with units
    Serial.println("=== SENSOR READINGS (10 sec interval) ===");
    Serial.println("pH: " + String(currentData.ph, 2) + " pH");
    Serial.println("Temperature: " + String(currentData.temperature, 1) + " °C");
    Serial.println("Humidity: " + String(currentData.humidity, 1) + " %");
    Serial.println("Soil Moisture: " + String(currentData.moisture) + " %");
    Serial.println("Nitrogen: " + String(currentData.nitrogen) + " mg/kg");
    Serial.println("Phosphorus: " + String(currentData.phosphorus) + " mg/kg");
    Serial.println("Potassium: " + String(currentData.potassium) + " mg/kg");
    Serial.println("==========================================");
  }
}

void readSensors() {
  readPHSensor();
  
  currentData.temperature = dht.readTemperature();
  currentData.humidity = dht.readHumidity();
  
  if (isnan(currentData.temperature)) currentData.temperature = 0.0;
  if (isnan(currentData.humidity)) currentData.humidity = 0.0;
  
  int moistureRaw = analogRead(MOISTURE_PIN);
  currentData.moisture = map(moistureRaw, dryValue, wetValue, 0, 100);
  currentData.moisture = constrain(currentData.moisture, 0, 100);
  
  readNPKSensor();
  
  currentData.timestamp = millis();
  
  readings[readingIndex] = currentData;
  readingIndex = (readingIndex + 1) % averagingPeriod;
}

void readPHSensor() {
  if (Serial2.available()) {
    String sensorData = Serial2.readStringUntil('\n');
    sensorData.trim();
    
    int idxPH = sensorData.indexOf("PH:");
    if (idxPH >= 0) {
      int commaIndex = sensorData.indexOf(",", idxPH);
      String phPart;
      if (commaIndex > 0) {
        phPart = sensorData.substring(idxPH + 3, commaIndex);
      } else {
        phPart = sensorData.substring(idxPH + 3);
      }
      phPart.trim();
      currentData.ph = phPart.toFloat();
      currentData.ph = constrain(currentData.ph, 0.0, 14.0);
    }
  } else {
    currentData.ph = 7.0;
  }
}

void readNPKSensor() {
  uint8_t result = npkNode.readHoldingRegisters(NPK_REG_N, 3);
  
  if (result == npkNode.ku8MBSuccess) {
    currentData.nitrogen = npkNode.getResponseBuffer(0);
    currentData.phosphorus = npkNode.getResponseBuffer(1);
    currentData.potassium = npkNode.getResponseBuffer(2);
  } else {
    currentData.nitrogen = 0;
    currentData.phosphorus = 0;
    currentData.potassium = 0;
  }
}

void preTransmission() {
  digitalWrite(NPK_RE_PIN, HIGH);
}

void postTransmission() {
  digitalWrite(NPK_RE_PIN, LOW);
}

void calculateAverage() {
  float sumPH = 0, sumTemp = 0, sumHumidity = 0, sumMoisture = 0;
  int sumN = 0, sumP = 0, sumK = 0;
  
  for (int i = 0; i < averagingPeriod; i++) {
    sumPH += readings[i].ph;
    sumTemp += readings[i].temperature;
    sumHumidity += readings[i].humidity;
    sumMoisture += readings[i].moisture;
    sumN += readings[i].nitrogen;
    sumP += readings[i].phosphorus;
    sumK += readings[i].potassium;
  }
  
  averageData.ph = sumPH / averagingPeriod;
  averageData.temperature = sumTemp / averagingPeriod;
  averageData.humidity = sumHumidity / averagingPeriod;
  averageData.moisture = sumMoisture / averagingPeriod;
  averageData.nitrogen = sumN / averagingPeriod;
  averageData.phosphorus = sumP / averagingPeriod;
  averageData.potassium = sumK / averagingPeriod;
  averageData.timestamp = millis();
}

void createCSVHeader() {
  File dataFile = SPIFFS.open("/sensor_data.csv", "w");
  if (dataFile) {
    dataFile.println("Timestamp,pH,Temperature(°C),Humidity(%),Moisture(%),Nitrogen(mg/kg),Phosphorus(mg/kg),Potassium(mg/kg)");
    dataFile.close();
    Serial.println("CSV header with units created in internal storage");
  }
}

void logSensorDataToCSV() {
  if (!spiffsInitialized) return;
  
  File dataFile = SPIFFS.open("/sensor_data.csv", "a");
  if (dataFile) {
    String csvRow = String(millis()) + "," + 
                   String(currentData.ph, 2) + "," +
                   String(currentData.temperature, 1) + "," +
                   String(currentData.humidity, 1) + "," +
                   String(currentData.moisture) + "," +
                   String(currentData.nitrogen) + "," +
                   String(currentData.phosphorus) + "," +
                   String(currentData.potassium);
    
    dataFile.println(csvRow);
    dataFile.close();
    
    Serial.println("Data logged to CSV");
  }
}

void handleDownloadCSV() {
  if (SPIFFS.exists("/sensor_data.csv")) {
    File file = SPIFFS.open("/sensor_data.csv", "r");
    if (file) {
      // Read file size first
      size_t fileSize = file.size();
      
      // Send the CSV file to client
      server.setContentLength(fileSize);
      server.send(200, "text/csv", "");
      
      // Stream the file content
      while (file.available()) {
        server.sendContent(file.readString());
      }
      file.close();
      
      // Delete the file after successful download
      if (SPIFFS.remove("/sensor_data.csv")) {
        Serial.println("CSV file cleared after download");
        
        // Recreate the file with headers for future logging
        createCSVHeader();
        Serial.println("New CSV file created with headers");
      } else {
        Serial.println("Failed to clear CSV file");
      }
      
    } else {
      server.send(500, "text/plain", "Error opening CSV file");
    }
  } else {
    server.send(404, "text/plain", "CSV file not found");
  }
}

void handleSensorData() {
  StaticJsonDocument<600> doc;
  doc["ph"] = currentData.ph;
  doc["ph_unit"] = "pH";
  doc["temperature"] = currentData.temperature;
  doc["temperature_unit"] = "°C";
  doc["humidity"] = currentData.humidity;
  doc["humidity_unit"] = "%";
  doc["moisture"] = currentData.moisture;
  doc["moisture_unit"] = "%";
  doc["nitrogen"] = currentData.nitrogen;
  doc["nitrogen_unit"] = "mg/kg";
  doc["phosphorus"] = currentData.phosphorus;
  doc["phosphorus_unit"] = "mg/kg";
  doc["potassium"] = currentData.potassium;
  doc["potassium_unit"] = "mg/kg";
  doc["timestamp"] = currentData.timestamp;
  doc["type"] = "current";
  
  String jsonString;
  serializeJson(doc, jsonString);
  server.send(200, "application/json", jsonString);
}

void handleAverageData() {
  StaticJsonDocument<600> doc;
  doc["ph"] = averageData.ph;
  doc["ph_unit"] = "pH";
  doc["temperature"] = averageData.temperature;
  doc["temperature_unit"] = "°C";
  doc["humidity"] = averageData.humidity;
  doc["humidity_unit"] = "%";
  doc["moisture"] = averageData.moisture;
  doc["moisture_unit"] = "%";
  doc["nitrogen"] = averageData.nitrogen;
  doc["nitrogen_unit"] = "mg/kg";
  doc["phosphorus"] = averageData.phosphorus;
  doc["phosphorus_unit"] = "mg/kg";
  doc["potassium"] = averageData.potassium;
  doc["potassium_unit"] = "mg/kg";
  doc["timestamp"] = averageData.timestamp;
  doc["type"] = "average";
  
  String jsonString;
  serializeJson(doc, jsonString);
  server.send(200, "application/json", jsonString);
}

void handleRoot() {
  String html = R"(
    <!DOCTYPE html>
    <html>
    <head><title>Agricultural IoT System</title></head>
    <body>
      <h1>Smart Agriculture Monitoring</h1>
      <p>All readings updated every 10 seconds</p>
      <p>Endpoints:</p>
      <ul>
        <li>/sensors - Current sensor readings with units</li>
        <li>/average - 5-reading averaged data with units</li>
        <li>/download - Download CSV data (clears after download)</li>
      </ul>
    </body>
    </html>
  )";
  server.send(200, "text/html", html);
}

void handleCalibration() {
  server.send(200, "application/json", "{\"status\":\"calibration_received\"}");
}