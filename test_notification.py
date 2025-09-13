#!/usr/bin/env python3
import sys
import os
import logging
from fall_detection_gui import Config, NotificationManager

# Add the current directory to the path so we can import fall_detection_gui
sys.path.insert(0, os.path.abspath('.'))

# Configure logging
logging.basicConfig(
    level=logging.DEBUG,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler('notification_test.log')
    ]
)
logger = logging.getLogger('NotificationTest')

def test_notification():
    # Create a config with the same settings as the main app
    config = Config()
    
    # Enable debug logging for the notification manager
    logger.info("=== Testing Notification Manager ===")
    logger.info(f"Pushover enabled: {config.pushover_enabled}")
    logger.info(f"App token: {config.pushover_app_token[:4]}...{config.pushover_app_token[-4:]}")
    logger.info(f"API token: {config.pushover_api_token[:4]}...{config.pushover_api_token[-4:]}")
    logger.info(f"Device: {config.pushover_device}")
    
    # Create the notification manager
    notification_manager = NotificationManager(config)
    
    # Test sending a notification
    logger.info("\n=== Sending test notification ===")
    success = notification_manager.send_fall_alert(0.97, 1726224258.0)
    
    if success:
        logger.info("Test notification sent successfully!")
    else:
        logger.error("Failed to send test notification")

if __name__ == "__main__":
    test_notification()
