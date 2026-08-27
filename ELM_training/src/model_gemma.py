from transformers import GemmaForCausalLM, GemmaConfig
from typing import Optional
import torch

class GemmaForEmbeddingConfig(GemmaConfig):
    
    model_type = "gemma"
    
    def __init__(
        self,
        dim_embed_domain=768,
        dim_adapter_hidden=2048,
        **kwargs
    ):
        super().__init__(**kwargs)
        self.dim_embed_domain = dim_embed_domain
        self.dim_adapter_hidden = dim_adapter_hidden

class GemmaForEmbeddingLM(GemmaForCausalLM):
    
    config_class = GemmaForEmbeddingConfig
    
    def __init__(self, config):
        super().__init__(config) 
        self.dim_embed_domain = config.dim_embed_domain
        self.dim_adapter_hidden = config.dim_adapter_hidden
        # Get the dimension of the token embeddings
        self.dim_embed_token = self.model.embed_tokens.embedding_dim

        # Initialize adapter in __init__
        self.adapter = torch.nn.Sequential(
            torch.nn.Linear(self.dim_embed_domain, self.dim_adapter_hidden),
            torch.nn.ReLU(),
            torch.nn.Linear(self.dim_adapter_hidden, self.dim_embed_token)
        )
    
    def forward(
        self,
        *args,
        input_ids: torch.LongTensor = None,
        attention_mask: Optional[torch.Tensor] = None,
        domain_embeddings=None,
        **kwargs
    ):
        # start with embedding input_ids 
        embs = self.model.embed_tokens(input_ids)
        emb_i = 0
        # loop each batch
        for i in range(embs.shape[0]):
            # loop each instance in a batch
            for j in range(embs.shape[1]):
                # 需要確認 Gemma 的特殊 token ID
                # 可能需要調整這個 ID
                if input_ids[i,j] == 128002: # 需要確認 Gemma 的 emb_token ID
                    embs[i,j] = self.adapter(domain_embeddings[emb_i])
                    emb_i += 1
        kwargs['inputs_embeds']=embs
        kwargs['input_ids']=None
        return super().forward(*args, **kwargs)

    def prepare_inputs_for_generation(
        self,
        *args,
        input_ids: torch.LongTensor = None,
        attention_mask: Optional[torch.Tensor] = None,
        domain_embeddings=None,
        **kwargs
    ):
        output = super().prepare_inputs_for_generation(*args, **kwargs)
        output.update({"domain_embeddings": domain_embeddings})
        return output

# helper function to initialize the embedding model from a causal LM checkpoint
def initialize_embedding_model_from_causal_lm(
    pretrained_model_name_or_path,
    dim_embed_domain=768,
    dim_adapter_hidden=2048
):
    """
    Load a GemmaForEmbeddingLM model with adapter weights from a GemmaForCausalLM checkpoint.
    """
    # Load the original config from the pretrained model
    original_config = GemmaConfig.from_pretrained(pretrained_model_name_or_path)
    
    # Create embedding config based on the original config
    embedding_config = GemmaForEmbeddingConfig(
        **original_config.to_dict(),
        dim_embed_domain=dim_embed_domain,
        dim_adapter_hidden=dim_adapter_hidden
    )
    
    print("Initializing embedding model with the new config (adapter will be initialized randomly)")
    embedding_model = GemmaForEmbeddingLM(embedding_config)
    
    print("Loading the weights from the pretrained model")
    causal_lm_model = GemmaForCausalLM.from_pretrained(
        pretrained_model_name_or_path
    )
    
    print("Getting the state dict from the pretrained model")
    causal_lm_state_dict = causal_lm_model.state_dict()
    
    embedding_model_keys = set(embedding_model.state_dict().keys())
    filtered_state_dict = {
        k: v for k, v in causal_lm_state_dict.items() 
        if k in embedding_model_keys and not k.startswith('adapter.')
    }

    print("Loading the state dict into our embedding model")
    embedding_model.load_state_dict(filtered_state_dict, strict=False)
    
    return embedding_model