"""Module 1: Document chatbot (RAG).

pdf_reader   -> get the text of each PDF page
chunker      -> cut the text into small overlapping pieces ("chunks")
embeddings   -> turn text into vectors (lists of numbers that capture meaning)
vector_store -> save vectors in Chroma and find the closest ones to a question
service      -> the steps above put together: upload, ask, summarize, key points
"""
