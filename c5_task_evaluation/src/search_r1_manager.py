from .search_r1_generation import LLMGenerationManager
from utils.general_utils import passages2string
'''
The original LLMGenerationManager that orchestrates -> search r1 -> VLLM -> splade++ uses
a network call to send the retrieved documents and save it into the context of the VLLM model.
Instead, we are using a local model. Therefore we will create a subclass where we only implement
that batch function.
'''
class localLLMGenerationManager(LLMGenerationManager):
    def __init__(self, tokenizer, search_r1_adapter, config, is_validation, search_func):
        super().__init__(tokenizer, search_r1_adapter, config, is_validation)
        self.search_func = search_func
        self.reasoning_path = []
        self.prediction = None

    def execute_predictions(self, predictions, pad_token: str, active_mask=None, do_search=True): # we need this to store the self.prediction. Else we cannot use that for evaluation.
        actions, contents = self.postprocess_predictions(predictions)
        for action, content in zip(actions, contents):
            if action == "answer":
                self.prediction = content

        return super().execute_predictions(predictions, pad_token, active_mask, do_search)



    def batch_search(self, queries):
        results = []
        for query in queries:
            docs, ranked_list = self.search_func(query)
            results.append(passages2string(docs))
            step_entry = {'think': '', 'search_query': query, 'docs': docs, 'ranked_list': ranked_list} # think doesn't exist in our model yet.
            self.reasoning_path.append(step_entry)
        return results
       
