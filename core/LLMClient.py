import os
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()  # 讀取 .env 檔，把 OPENAI_API_KEY 載入環境變數

class LLMClient:
    def __init__(self, model="gpt-4o-mini"):
        # OpenAI() 會自動去環境變數找 OPENAI_API_KEY，不用手動傳
        self.client = OpenAI()
        self.model = model

    def chat(self, system_prompt, user_message):
        """送出 system + user，回傳模型生成的文字"""
        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_message},
            ],
        )
        return response.choices[0].message.content

if __name__ == "__main__":
    client = LLMClient()
    reply = client.chat("你是一個友善的助手。", "用一句話說明什麼是德州撲克。")
    print(reply)