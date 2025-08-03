# Large Language Models (LLMs) & Text Generation - OpenAI Chatbot

This project demonstrates how to build a semantic search-based chatbot using OpenAI's API and character descriptions from theater, television, and film productions.

## Project Overview

The chatbot uses semantic search to find relevant character information based on user queries. It's designed for creative professionals who need to find characters that align with specific narrative elements, settings, or personality traits for their productions.

## Key Features

- **Semantic Search**: Uses OpenAI embeddings to find semantically similar character descriptions
- **Character Database**: Contains 55 fictional characters from theater, TV, and film
- **Creative Use Case**: Helps writers and creators find characters for their productions
- **OpenAI Integration**: Leverages GPT models for natural language understanding
- **Embedding Storage**: Efficiently stores and retrieves character embeddings

## Technical Details

### Dataset
- **Source**: Character descriptions from theater, television, and film
- **Size**: 55 fictional characters
- **Columns**: Name, Description, Medium, Setting
- **Format**: Combined into narrative text for semantic search

### Architecture
- **Embedding Model**: text-embedding-ada-002
- **Completion Model**: GPT-3.5-turbo or similar
- **Search Method**: Cosine similarity on embeddings
- **Data Storage**: CSV with embedded representations

### Character Data Structure
Each character entry is transformed into a narrative format:
```
"The name of the character is [Name]. [Description]. [Name] lives in [Setting]. [Name] usually appears in [Medium] productions."
```

## Installation

### Prerequisites
- Python 3.8+
- OpenAI API key
- Jupyter Notebook or JupyterLab

### Dependencies
```bash
pip install openai
pip install pandas
pip install numpy
pip install tiktoken
```

## Usage

### 1. Setup OpenAI API
```python
import openai
openai.api_key = "YOUR_OPENAI_API_KEY"
```

### 2. Data Preparation
```python
# Load character data
df = pd.read_csv('./data/character_descriptions.csv')

# Create narrative text
df['text'] = 'Name of the character is ' + df['Name'] + '. ' + df['Description'] + ' Lives in ' + df['Setting'] + '. ' + df['Name'] + ' usually likes to act in a ' + df['Medium'] + '.'
```

### 3. Generate Embeddings
```python
# Generate embeddings for all characters
embeddings = []
for index, row in df.iterrows():
    response = openai.Embedding.create(
        input=row["text"],
        engine="text-embedding-ada-002"
    )
    embeddings.extend([data["embedding"] for data in response["data"]])
df["embeddings"] = embeddings
```

### 4. Semantic Search Function
```python
def question_embeddings(question):
    response = openai.Embedding.create(
        input=question,
        engine="text-embedding-ada-002"
    )
    return response["data"][0]["embedding"]

def distances_from_embeddings(query_embedding, embeddings, distance_metric="cosine"):
    # Calculate distances between query and all embeddings
    # Return sorted results
```

## Project Structure

```
2 Large Language Models (LLMs) & Text Generation/
├── Build an OpenAI Chatbot.ipynb
└── data/
    ├── character_descriptions.csv
    └── character_descriptions_embeddings.csv
```

## Use Cases

### For Creative Professionals
- **Character Discovery**: Find characters based on personality traits
- **Setting Matching**: Discover characters from specific locations or time periods
- **Medium Selection**: Find characters suitable for theater, film, or TV
- **Narrative Alignment**: Match characters to story themes or plot requirements

### Example Queries
- "Find characters who are mysterious and live in urban settings"
- "Show me characters from historical periods"
- "Find characters suitable for a comedy production"
- "Characters who are leaders or authority figures"

## Key Learning Outcomes

1. **Semantic Search**: Understand how embeddings enable semantic similarity
2. **OpenAI API**: Learn to use OpenAI's embedding and completion APIs
3. **Data Preprocessing**: Transform structured data for semantic search
4. **Creative AI Applications**: Apply AI to creative and entertainment domains

## Performance Considerations

- **API Costs**: Embedding generation incurs OpenAI API costs
- **Caching**: Store embeddings to avoid regenerating them
- **Query Optimization**: Limit search results for better performance
- **Rate Limiting**: Handle OpenAI API rate limits appropriately

## Extensions

This project can be extended to:
- **Multi-modal Search**: Include character images or audio clips
- **Dynamic Character Creation**: Generate new character descriptions
- **Collaborative Filtering**: Recommend characters based on user preferences
- **Real-time Updates**: Add new characters to the database dynamically

## Troubleshooting

- **API Key Issues**: Ensure your OpenAI API key is valid and has sufficient credits
- **Embedding Errors**: Check that the embedding model is available
- **Memory Issues**: For large datasets, consider batch processing embeddings
- **Rate Limits**: Implement exponential backoff for API rate limiting

## References

- [OpenAI API Documentation](https://platform.openai.com/docs)
- [Text Embeddings Guide](https://platform.openai.com/docs/guides/embeddings)
- [Semantic Search Tutorial](https://platform.openai.com/docs/guides/embeddings/use-cases)
- [Character Development Resources](https://en.wikipedia.org/wiki/Character_development) 