#!/usr/bin/env python3
import requests
import logging

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler('pushover_test.log')
    ]
)
logger = logging.getLogger('PushoverTest')

def test_pushover(app_token, api_token, device=None):
    """Test sending a notification via Pushover"""
    url = "https://api.pushover.net/1/messages.json"
    
    data = {
        "token": app_token,
        "user": api_token,
        "message": "This is a test notification from Fall Detection System",
        "title": "Test Notification",
        "sound": "pushover"
    }
    
    if device:
        data["device"] = device
    
    try:
        logger.info("Sending test notification to Pushover...")
        logger.info(f"URL: {url}")
        logger.info(f"Data (tokens masked): {mask_sensitive_data(data)}")
        
        response = requests.post(url, data=data, timeout=10)
        response.raise_for_status()
        
        logger.info(f"Success! Response: {response.text}")
        return True
        
    except requests.exceptions.RequestException as e:
        logger.error(f"Failed to send notification: {e}")
        if hasattr(e, 'response') and e.response is not None:
            try:
                error_details = e.response.json()
                logger.error(f"Error details: {error_details}")
                logger.error(f"Status code: {e.response.status_code}")
            except:
                logger.error(f"Response text: {e.response.text}")
        return False

def mask_sensitive_data(data):
    """Mask sensitive data in the request for logging"""
    masked = data.copy()
    if 'token' in masked:
        masked['token'] = f"{masked['token'][:4]}...{masked['token'][-4:]}" if masked['token'] else 'EMPTY'
    if 'user' in masked:
        masked['user'] = f"{masked['user'][:4]}...{masked['user'][-4:]}" if masked['user'] else 'EMPTY'
    return masked

if __name__ == "__main__":
    # Use the same tokens as in the main application
    APP_TOKEN = "a9mtsswxmffu6qxtbayv6ti8kc6bud"  # app token
    API_TOKEN = "u4et9ismf1bbebfp8aqddwsphswuou"  # user/group key
    DEVICE = "huaweiy92018"
    
    logger.info("Starting Pushover test...")
    logger.info(f"App token: {APP_TOKEN[:4]}...{APP_TOKEN[-4:]}")
    logger.info(f"API token: {API_TOKEN[:4]}...{API_TOKEN[-4:]}")
    logger.info(f"Device: {DEVICE}")
    
    success = test_pushover(APP_TOKEN, API_TOKEN, DEVICE)
    
    if success:
        logger.info("Pushover test completed successfully! Check your device for the test notification.")
    else:
        logger.error("Pushover test failed. Check the logs for details.")
