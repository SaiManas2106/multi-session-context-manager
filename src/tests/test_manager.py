import pytest
from agent.manager import ContextManager
from unittest.mock import patch, MagicMock

@patch('agent.manager.Initializer', autospec=True)
@patch('agent.manager.Retriever', autospec=True)
@patch('agent.manager.Summarizer', autospec=True)
@patch('agent.manager.get_embedder', autospec=True)
def test_handle_task(mock_embedder, mock_summarizer, mock_retriever, mock_initializer):
    mock_initializer.return_value.initialize.return_value = {'project_summary':'ok','previous_memory':[]}
    mock_retriever.return_value.retrieve_jit.return_value = {'documents': [['doc1','doc2']], 'metadatas': [[]]}
    mock_summarizer.return_value.compress_decisions.return_value = 'compressed'
    mock_embedder.return_value.embed_documents.return_value = [[0.1]*1536]
    cm = ContextManager()
    res = cm.initialize_session('.', 's1')
    assert 'project_summary' in res
    out = cm.handle_task('.', 's1', 'Fix bug in foo')
    assert 'compressed_memory' in out
