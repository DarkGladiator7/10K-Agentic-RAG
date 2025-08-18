"this module is used for loading the image related data and vector db retriever"
from dotenv import load_dotenv
from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import FAISS
load_dotenv()

class load_vector_database():
    "This class is usefull for loading the vector Dbs"
    def __init__(self):
        self.image_vector_db_path = r"D:\OneDrive - Indium Software India Private Limited\Projects\10K_Project_APIs\faiss_vector_dbs\multimodel_vector_db"
        self.text_vector_db_path = r"D:\OneDrive - Indium Software India Private Limited\Projects\10K_Project_APIs\faiss_vector_dbs\10K_vector_db"
        self.embeddings = OpenAIEmbeddings()
    
    def get_image_retriever(self):
        image_vectorstore_10k = FAISS.load_local(self.image_vector_db_path, 
                                        self.embeddings, allow_dangerous_deserialization=True)
        image_retriever_10k = image_vectorstore_10k.as_retriever(search_kwargs={"k": 4})  
        return image_vectorstore_10k, image_retriever_10k, self.image_vector_db_path
    
    def get_text_retriever(self):
        vectorstore = FAISS.load_local(self.text_vector_db_path,
                                       self.embeddings, allow_dangerous_deserialization=True)
        retriever = vectorstore.as_retriever(
            search_kwargs={"k": 4}
        )
        return retriever, vectorstore, self.text_vector_db_path
    
    def get_vector_store_files(self,vectorstore):
        doc_list = set()
        for _, doc in enumerate(vectorstore.docstore._dict.values()):
            doc_list.add(doc.metadata.get("source_file", "Unknown"))

        vectorstore_source_files = ' ,'.join(doc_list)
        return vectorstore_source_files
    
    def get_img_vector_store_companies(self,img_vector_store):
        doc_list = set()
        for _, doc in enumerate(img_vector_store.docstore._dict.values()):
            doc_list.add(doc.metadata.get("company", "Unknown"))

        vectorstore_source_companies = ' ,'.join(doc_list)
        return vectorstore_source_companies


