# Building Generative AI Solutions - Personalized Real Estate Agent

This project demonstrates how to build a conversational AI agent for real estate recommendations using LangChain and OpenAI. The agent provides personalized property recommendations based on user preferences and requirements.

## Project Overview

The Personalized Real Estate Agent is an intelligent chatbot that helps users find suitable properties by understanding their preferences, budget, and requirements. It uses LangChain's conversational retrieval capabilities to provide contextually relevant recommendations from a database of property listings.

## Key Features

- **Conversational Interface**: Natural language interaction with users
- **Personalized Recommendations**: Tailored property suggestions based on user preferences
- **Memory Management**: Maintains conversation context across interactions
- **Vector Search**: Semantic search through property database
- **Real Estate Domain Knowledge**: Specialized knowledge for property recommendations

## Technical Details

### Architecture
- **Framework**: LangChain for conversational AI
- **LLM**: OpenAI GPT-3.5-turbo for natural language understanding
- **Vector Database**: ChromaDB for semantic search
- **Embeddings**: OpenAI text-embedding-ada-002
- **Memory**: ConversationSummaryMemory for context retention

### Data Structure
The project generates and uses a CSV file with property information including:
- Neighborhood
- Location
- Bedrooms/Bathrooms
- House size (sqft)
- Price
- Description
- Neighborhood description

## Installation

### Prerequisites
- Python 3.8+
- OpenAI API key
- Jupyter Notebook or JupyterLab

### Dependencies
```bash
pip install -r requirements.txt
```

The requirements.txt includes:
```
langchain==0.0.305
openai==0.28.1
pydantic>=1.10.12
pytest>=7.4.0
sentence-transformers>=2.2.0
transformers>=4.31.0
chromadb==0.4.12
jupyter==1.0.0
tiktoken==0.4.0
```

## Usage

### 1. Setup Environment
```python
import os
os.environ["OPENAI_API_KEY"] = "YOUR_OPENAI_API_KEY"
os.environ["OPENAI_API_BASE"] = "https://openai.vocareum.com/v1"
```

### 2. Generate Property Data
```python
from langchain.llms import OpenAI
from langchain.prompts import PromptTemplate

# Generate realistic property data
prompt = '''
Generate a CSV file containing information about {topic}. Include the following attributes: {attributes}. Use real-world examples and generate {rows} rows.
Output only the data—no introduction or conclusion.
'''
prompt_template = PromptTemplate(template=prompt, input_variables=['topic', 'attributes', 'rows'])

res = llm(prompt_template.format(
    topic="Homes", 
    attributes="Neighborhood, location, bedrooms, bathrooms, house size (sqft), price (k$), description, neighborhood description", 
    rows="10"
))
```

### 3. Build Conversational Agent
```python
from langchain.document_loaders.csv_loader import CSVLoader
from langchain.embeddings.openai import OpenAIEmbeddings
from langchain.vectorstores import Chroma
from langchain.memory import ConversationSummaryMemory
from langchain.chains.conversational_retrieval.base import ConversationalRetrievalChain

# Load and process data
loader = CSVLoader(file_path='home.csv')
documents = loader.load()

# Create vector store
embeddings = OpenAIEmbeddings()
vectorstore = Chroma.from_documents(documents, embeddings)

# Setup memory and chain
memory = ConversationSummaryMemory(llm=llm, memory_key="chat_history", return_messages=True)
qa_chain = ConversationalRetrievalChain.from_llm(llm, vectorstore.as_retriever(), memory=memory)
```

### 4. Interactive Chat
```python
# Start conversation
query = "I'm looking for a 3-bedroom house in San Francisco under $2M"
response = qa_chain({"question": query})
print(response['answer'])
```

## Project Structure

```
4 Building Generative AI Solutions/
├── Personalized Real Estate Agent.ipynb
├── requirements.txt
├── home.csv
├── HomeMatch.txt
└── README.md
```

## Use Cases

### For Home Buyers
- **Property Search**: Find properties matching specific criteria
- **Budget Planning**: Get recommendations within price range
- **Neighborhood Research**: Learn about different areas
- **Property Comparison**: Compare multiple properties

### For Real Estate Agents
- **Lead Qualification**: Understand client needs quickly
- **Property Matching**: Efficiently match clients to properties
- **Market Knowledge**: Access comprehensive property database
- **Client Communication**: Provide detailed property information

## Key Learning Outcomes

1. **LangChain Framework**: Learn to build conversational AI applications
2. **Vector Databases**: Understand semantic search and retrieval
3. **Memory Management**: Implement conversation context retention
4. **Domain-Specific AI**: Apply AI to real estate domain
5. **Data Generation**: Create realistic datasets for AI training

## Advanced Features

### Conversation Memory
- **Summary Memory**: Maintains conversation context efficiently
- **Context Retention**: Remembers user preferences across sessions
- **Personalization**: Adapts recommendations based on conversation history

### Semantic Search
- **Vector Embeddings**: Converts text to numerical representations
- **Similarity Matching**: Finds relevant properties based on descriptions
- **Multi-modal Search**: Search by various property attributes

### Data Management
- **Dynamic Updates**: Add new properties to the database
- **Data Validation**: Ensure data quality and consistency
- **Scalability**: Handle large property databases efficiently

## Performance Considerations

- **API Costs**: Monitor OpenAI API usage and costs
- **Response Time**: Optimize for quick response times
- **Memory Usage**: Efficient memory management for large datasets
- **Scalability**: Design for handling multiple concurrent users

## Extensions

This project can be extended to:
- **Multi-modal Interface**: Add image-based property search
- **Predictive Analytics**: Predict property values and market trends
- **Virtual Tours**: Integrate with virtual property tours
- **Mortgage Calculator**: Include financing and payment calculations
- **Market Analysis**: Provide market insights and trends

## Troubleshooting

- **API Key Issues**: Ensure OpenAI API key is valid and has sufficient credits
- **Memory Errors**: Reduce batch size or optimize memory usage
- **Vector Store Issues**: Check ChromaDB installation and configuration
- **LangChain Version**: Ensure compatibility with LangChain version

## References

- [LangChain Documentation](https://python.langchain.com/)
- [ChromaDB Documentation](https://docs.trychroma.com/)
- [OpenAI API Documentation](https://platform.openai.com/docs)
- [Real Estate Data Standards](https://www.reso.org/) 