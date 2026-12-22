'''
將search的多段文字拼成一段带编号、能标出处的文字
'''
def build_context(results):
    """把检索结果组成带编号的 context 字串"""
    lines = [f"[{i}]:{item['content']}" for i, item in enumerate(results,start=1)]
    return '\n'.join(lines)
    