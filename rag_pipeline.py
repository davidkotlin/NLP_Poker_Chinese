'''
將
1.檢索
2.產生
3.LLM
串起來
'''
from core.generator import PromptBuilder
from core.LLMClient import LLMClient
from core.reranker import RerankStrategy
from core.text_processor import TextPreprocessor
from core.vectorizer import VectorizationStrategy
# from core.clustering import ClusteringStrategy
from core.embedding import EmbeddingStrategy, reciprocal_rank_fusion
from check.check_faithfulness import check_faithfulness
from formal_search_engine import PokerSearchEngine
class RAGPipeline:
    def __init__(self,retriever, prompt_builder, llm_client):
        '''三個零件從外面傳進來，pipeline 不自己 new 它們'''
        self.retriever = retriever
        self.prompt_builder = prompt_builder
        self.llm_client = llm_client
    def answer(self,question):
        result = self.retriever.search(question,5)
        user_msg = self.prompt_builder.build(result,question)
        reply = self.llm_client.chat(self.prompt_builder.system_prompt,user_msg)
        return {'answer': reply, 'context': result}
class FakeRetriever:
    '''測試用'''
    def search(self, question):
        return [
        {"score": 0.91, "content": "翻牌前加注者在翻牌後第一個下注，稱為持續下注。", "label": "隨便"},
        {"score": 0.85, "content": "全押是把手上所有籌碼一次下注出去。", "label": "隨便"},
    ]
if __name__ == '__main__':
    model_dir = "models"
    print("正在啟動各項核心模組...")
            
    # 文字清理器 (無權重，只需設定檔)
    my_preprocessor = TextPreprocessor(
        dict_path="dict/custom_words.txt", 
        stop_path="dict/stopwords.txt"
    )
    my_embedder = EmbeddingStrategy()
    my_embedder.load_model(f"{model_dir}/doc_embeddings.joblib")
    # 向量化器 (喚醒字典與矩陣)
    my_vectorizer = VectorizationStrategy()
    my_vectorizer.load_model(
        vec_path=f"{model_dir}/tfidf_vectorizer.joblib", 
        mat_path=f"{model_dir}/tfidf_matrix.joblib"
    )
    my_reranker = RerankStrategy()
    engine = PokerSearchEngine(my_preprocessor, my_vectorizer, my_embedder, my_reranker, model_dir)
    pipeline = RAGPipeline(engine, PromptBuilder(), LLMClient())
    while True:
        user_query = input("\n🔍 請輸入你想查詢的撲克問題 (例如：怎麼算底池賠率？)：")
        if user_query.lower() in ['exit', 'q', 'quit']:
            print("系統關閉，下次見！👋")
            break
        if not user_query.strip():
            continue
        ans = pipeline.answer(user_query)
        # print("=" * 60,ans['answer'],"=" * 60,sep='\n')
        # print("=" * 60,'上下文',"=" * 60,sep='\n')
        # print("=" * 60,ans['context'],"=" * 60,sep='\n')
        check_faithfulness(ans['answer'],ans['context'])