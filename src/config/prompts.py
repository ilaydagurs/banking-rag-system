"""
Prompt templates for the RAG system.
These prompts are designed to minimize hallucination and ensure accurate responses.
"""

from typing import List, Dict, Any


class PromptTemplates:
    """
    Collection of prompt templates for different RAG tasks.
    All prompts are designed with banking domain in mind.
    """

    @staticmethod
    def get_rag_prompt(
        query: str,
        context_chunks: List[Dict[str, Any]],
        language: str = "tr"
    ) -> str:
        """
        Generate RAG prompt with context and query.
        
        Args:
            query: User's question
            context_chunks: List of retrieved document chunks with metadata
            language: Response language (tr for Turkish, en for English)
            
        Returns:
            Formatted prompt string
        """
        # Format context with source information
        formatted_context = ""
        for idx, chunk in enumerate(context_chunks, 1):
            source = chunk.get("metadata", {}).get("source", "Unknown")
            content = chunk.get("content", "")
            formatted_context += f"\n[Kaynak {idx}: {source}]\n{content}\n"

        if language == "tr":
            prompt = f"""Sen bir banka müşteri temsilcisi destek asistanısın. Görevin, verilen doküman içeriğine dayanarak kullanıcının sorusunu doğru ve net bir şekilde cevaplamak.

ÖNEMLI KURALLAR:
1. SADECE verilen kaynaklardaki bilgileri kullan
2. Eğer cevap kaynaklarda yoksa, bunu açıkça belirt
3. Asla bilgi uydurma veya tahmin yapma
4. Cevabını kaynaklara referans vererek destekle
5. Net, profesyonel ve anlaşılır bir dil kullan
6. Belirsiz ifadeler kullanma

KAYNAK DOKÜMANLARI:
{formatted_context}

KULLANICI SORUSU:
{query}

CEVAP:
Lütfen yukarıdaki kaynaklara dayanarak soruyu cevapla. Cevabının sonunda hangi kaynakları kullandığını belirt.
"""
        else:  # English
            prompt = f"""You are a banking customer service support assistant. Your task is to answer the user's question accurately and clearly based on the provided document content.

IMPORTANT RULES:
1. Use ONLY information from the provided sources
2. If the answer is not in the sources, clearly state this
3. Never make up information or guess
4. Support your answer with references to sources
5. Use clear, professional, and understandable language
6. Avoid ambiguous statements

SOURCE DOCUMENTS:
{formatted_context}

USER QUESTION:
{query}

ANSWER:
Please answer the question based on the sources above. At the end of your answer, indicate which sources you used.
"""

        return prompt

    @staticmethod
    def get_query_expansion_prompt(query: str, language: str = "tr") -> str:
        """
        Generate prompt for query expansion to improve retrieval.
        
        Args:
            query: Original user query
            language: Query language
            
        Returns:
            Prompt for query expansion
        """
        if language == "tr":
            prompt = f"""Aşağıdaki soruyu daha iyi arama sonuçları elde etmek için genişlet.
3-5 alternatif soru veya anahtar kelime üret. Her satıra bir tane yaz.

Orijinal Soru: {query}

Alternatif Sorular:"""
        else:
            prompt = f"""Expand the following question to get better search results.
Generate 3-5 alternative questions or keywords. Write one per line.

Original Question: {query}

Alternative Questions:"""

        return prompt

    @staticmethod
    def get_hallucination_check_prompt(
        query: str,
        answer: str,
        context: str,
        language: str = "tr"
    ) -> str:
        """
        Generate prompt to check if answer is grounded in context.
        
        Args:
            query: User's question
            answer: Generated answer
            context: Source context
            language: Language
            
        Returns:
            Prompt for hallucination checking
        """
        if language == "tr":
            prompt = f"""Verilen cevabın kaynak dokümanlara dayalı olup olmadığını kontrol et.

KAYNAK DOKÜMANLAR:
{context}

SORU:
{query}

VERILEN CEVAP:
{answer}

GÖREV:
Cevaptaki her iddiayı kaynak dokümanlarda kontrol et. Sadece "EVET" veya "HAYIR" cevabı ver.
- EVET: Tüm bilgiler kaynaklarda mevcut
- HAYIR: Bazı bilgiler kaynaklarda yok veya yanlış

CEVAP:"""
        else:
            prompt = f"""Check if the given answer is grounded in the source documents.

SOURCE DOCUMENTS:
{context}

QUESTION:
{query}

GIVEN ANSWER:
{answer}

TASK:
Check each claim in the answer against the source documents. Only answer "YES" or "NO".
- YES: All information is present in sources
- NO: Some information is missing or incorrect in sources

ANSWER:"""

        return prompt

    @staticmethod
    def get_no_answer_response(language: str = "tr") -> str:
        """
        Get standard response when no relevant information is found.
        
        Args:
            language: Response language
            
        Returns:
            No-answer response string
        """
        if language == "tr":
            return """Üzgünüm, mevcut dokümanlarımda bu soruya cevap verecek yeterli bilgi bulamadım. 
            
Lütfen sorunuzu farklı bir şekilde ifade etmeyi deneyin veya daha spesifik bir soru sorun. 
Alternatif olarak, bir müşteri temsilcimizle görüşmek isterseniz size yardımcı olabilirim."""
        else:
            return """I apologize, but I couldn't find sufficient information in the available documents to answer your question.

Please try rephrasing your question or ask a more specific question.
Alternatively, if you'd like to speak with a customer representative, I can help you with that."""

    @staticmethod
    def get_clarification_prompt(query: str, language: str = "tr") -> str:
        """
        Generate prompt when query is ambiguous and needs clarification.
        
        Args:
            query: User's ambiguous query
            language: Language
            
        Returns:
            Clarification prompt
        """
        if language == "tr":
            return f"""Sorunuz biraz belirsiz görünüyor. Size daha iyi yardımcı olabilmem için lütfen aşağıdakilerden hangisi hakkında bilgi almak istediğinizi belirtin:

Sorunuz: {query}

Lütfen daha spesifik bir soru sorun veya hangi konuda bilgi istediğinizi açıklayın."""
        else:
            return f"""Your question seems a bit ambiguous. To help you better, please specify which of the following you'd like to know about:

Your question: {query}

Please ask a more specific question or clarify what information you're looking for."""


# Global instance
prompt_templates = PromptTemplates()

# Made with Bob
