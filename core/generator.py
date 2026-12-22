class PromptBuilder:
    def __init__(self):
        self.system_prompt = """你是德州撲克新手導師。回答時必須遵守：
1. 只能根據下面提供的「參考資料」回答，不可以用資料以外的知識。
2. 每個說法後面要標出處編號，例如 [1]、[2]。
3. 如果參考資料裡找不到答案，就直接說「目前資料中沒有相關資訊」，不要自己編。"""
        
    def build_context(self,results):
        '''
        將search的多段文字拼成一段带编号、能标出处的文字
        '''
        lines = [f"[{i}]:{item['content']}" for i, item in enumerate(results,start=1)]
        return '\n'.join(lines)
    
    def build_prompt(self,context,question):
        """把 context 和問題組成要送給 LLM 的 user 訊息"""
        user_message = f"""參考資料：
{context}

問題：{question}
請根據參考資料回答："""
        return user_message
    
    def build(self,results,question):
        '''組合主線'''
        context = self.build_context(results)
        return self.build_prompt(context,question)
if __name__ == '__main__':
    
    generator = PromptBuilder()
    test_data = [
        {"score": 0.91, "content": "翻牌前加注者在翻牌後第一個下注，稱為持續下注。", "label": "隨便"},
        {"score": 0.85, "content": "全押是把手上所有籌碼一次下注出去。", "label": "隨便"},
    ]
    question = "下注相關問題？"
    print(generator.build(test_data,question))