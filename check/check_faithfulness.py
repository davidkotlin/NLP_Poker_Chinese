'''
確認是否忠於規則
'''
from core.generator import PromptBuilder
import re

def check_faithfulness(answer, context):
    '''把答案拆句、印出來，讓人對照 context 逐句判斷有沒有依據'''
    sentences = [s.strip() for s in re.split(r"(\[\d+\])", answer) if s.strip()]
    print("=== 檢索到的 context（判斷依據）===")
    process = PromptBuilder()
    sen_ls = process.build_context(context)
    print(sen_ls)
    print("\n=== 逐句檢查 ===")
    explain = None
    idx = 1
    for e in sentences:
        if re.fullmatch(r"\[\d+\]",e):
            print(f'({idx}) {explain} => 出處{e}')
            explain = None
            idx += 1
        else:
            explain = e
    if explain is not None:
        print(f"({idx}) {explain}  →  ⚠️ 未標出處") 
if __name__ == '__main__':
    context = [
        {"score": 0.91, "content": "這本書適合初學者，用生活化例子講解。", "label": "x"},
        {"score": 0.85, "content": "這本書售價 500 元。", "label": "x"},
    ]
    answer = "這本書很適合新手[1]。它的內容用生活化的例子解說[1]。作者是一位知名教授。"
    check_faithfulness(answer, context)