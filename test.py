from model.graph import movi
import json

res = movi.invoke({
    'user_input': 'Hi, I am Aadi',
    'input_mode': 'text',
    'user_intents':  [
        "Show me active routes starting from 'MG Road' going north",
        "Create a new vehicle with license plate MH12AB1234, capacity 40",
        "Update driver Aadhaar 123456114569 set contact to  9999999999",
        "List daily trips with BookingPercent > 80, return tripId and displayName, limit 20",    
    ]
})

print(res)