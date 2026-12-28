CREATE DATABASE IF NOT EXISTS student_performance CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci;
USE student_performance;
CREATE TABLE IF NOT EXISTS predictions (
 id BIGINT AUTO_INCREMENT PRIMARY KEY,
 created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
 student_name VARCHAR(120) NOT NULL,
 features JSON NOT NULL,
 predicted_score DECIMAL(5,2) NOT NULL,
 risk_probability DECIMAL(5,4) NOT NULL,
 risk_label VARCHAR(20) NOT NULL,
 model_version VARCHAR(40) NOT NULL
);
