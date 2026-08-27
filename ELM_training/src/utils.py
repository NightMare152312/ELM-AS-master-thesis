import torch
import numpy as np

def count_trainable_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

def collate_function(examples):
    input_ids = []
    labels = []
    for example in examples:
        # Find the position of the generation token
        gen_tok_pos = example["input_ids"].index(128003) # 128003 maps to <|reserved_special_token_1|>, which we define it as generation token 
        # Create input_ids without the generation token
        input_ids.append(torch.tensor(example["input_ids"][:gen_tok_pos] + example["input_ids"][gen_tok_pos+1:], dtype=torch.long))
        # Create labels with -100 (ignored in loss calculation) for tokens before generation token
        # and actual tokens after generation token
        labels.append(torch.tensor([-100]*gen_tok_pos + example["input_ids"][gen_tok_pos+1:], dtype=torch.long))
    
    embs = [torch.tensor(x) for example in examples for x in example["domain_embeddings"]]
    
    return {"input_ids": torch.stack(input_ids), "domain_embeddings": embs, "labels": torch.stack(labels)}

def collate_function_dynamic_padding(examples):
    input_ids = []
    labels = []
    # -1 because we will not include generation token (i.e., 128003) in the resultant input_ids and labels
    max_length = max([len(example["input_ids"]) for example in examples]) - 1
    # use <|eot_id|> (i.e., 128009) for padding
    pad_token_id = 128009 

    for example in examples:
        gen_tok_pos = example["input_ids"].index(128003)
        # create an array with max_length, filled up by pad_token_id
        input_ids_padded = torch.full((max_length,), pad_token_id, dtype=torch.long)
        # filter out generation token
        ids_without_gen_token = example["input_ids"][:gen_tok_pos] + example["input_ids"][gen_tok_pos+1:]
        input_ids_padded[:len(ids_without_gen_token)] = torch.tensor(ids_without_gen_token) 
        input_ids.append(input_ids_padded)

        labels_padded = torch.full((max_length,), -100, dtype=torch.long)
        # set prompt [:gen_tok_pos] as -100
        # set pads [len(ids_without_gen_token):] as -100
        # only learn target, which is [gen_tok_pos:len(ids_without_gen_token)]
        labels_padded[gen_tok_pos:len(ids_without_gen_token)] = input_ids_padded[gen_tok_pos:len(ids_without_gen_token)]
        labels.append(labels_padded)

    embs = [torch.tensor(x) for example in examples for x in example["domain_embeddings"]] 

    return {"input_ids": torch.stack(input_ids), "domain_embeddings": embs, "labels": torch.stack(labels)}

def pairwise_cosine_similarity(a, b):
    # Compute dot products row-wise
    dot_products = np.sum(a * b, axis=1)
    
    # Compute norms
    norm_a = np.linalg.norm(a, axis=1)
    norm_b = np.linalg.norm(b, axis=1)
    
    # Avoid division by zero
    norm_product = norm_a * norm_b
    norm_product[norm_product == 0] = 1e-8  # small epsilon to avoid zero-division
    
    # Compute cosine similarity
    cosine_sim = dot_products / norm_product
    return cosine_sim.tolist()

def batch_inference(model, tokenizer, embeddings, device, task="abstract", repetition_penalty=1.0, temperature=0.7):
    """
    Run inference in batch mode.
    
    Args:
        model: The model to use for inference
        tokenizer: The tokenizer for the model
        embeddings: List of embeddings for each input
        device: Device to run inference on (cuda or cpu)
        task: The task to run inference for
                
    Returns:
        List of generated outputs
    """
    
    # Process in batches
    input_ids_list = []
    for i in range(0, len(embeddings)):
        
        # Prepare inputs for each item in the batch
        if task == "abstract":
            chat = [
                {"role": "user", "content": "Provide the text of the post <|reserved_special_token_0|>"},
            ]
        elif task == "background":
            chat = [
                {"role": "user", "content": "Write the background section for the abstract <|reserved_special_token_0|>"},
            ]
        elif task == "objective":
            chat = [
                {"role": "user", "content": "Write the objective section for the abstract <|reserved_special_token_0|>"},
            ]
        elif task == "methods":
            chat = [
                {"role": "user", "content": "Write the methods section for the abstract <|reserved_special_token_0|>"},
            ]
        elif task == "results":
            chat = [
                {"role": "user", "content": "Write the results section for the abstract <|reserved_special_token_0|>"},
            ]
        elif task == "conclusions":
            chat = [
                {"role": "user", "content": "Write the conclusions section for the abstract <|reserved_special_token_0|>"},
            ]
        elif task == "pls":
            chat = [
                {"role": "user", "content": "Please write a plain language summary of the abstract <|reserved_special_token_0|>"},
            ]
            
        result = tokenizer.apply_chat_template(chat, return_tensors='pt', add_generation_prompt=True)
        input_ids = (result.input_ids if hasattr(result, 'input_ids') else result).to(device)
        input_ids_list.append(input_ids)

    # Get max length for padding
    max_length = max(ids.shape[1] for ids in input_ids_list)
        
    # Pad all inputs to max length
    padded_inputs = []
    prompt_lengths = []
    for input_ids in input_ids_list:
        prompt_length = input_ids.shape[1]
        prompt_lengths.append(prompt_length)
        
        # Pad to max length
        padding_length = max_length - prompt_length
        if padding_length > 0:
            padding = torch.full((1, padding_length), tokenizer.pad_token_id, dtype=torch.long, device=device)
            padded_input = torch.cat([input_ids, padding], dim=1)
        else:
            padded_input = input_ids
        
        padded_inputs.append(padded_input)
        
    # Stack all inputs into a batch
    batch_input_ids = torch.cat(padded_inputs, dim=0)
    
    # Convert embeddings to tensor
    batch_embs_tensor = [torch.tensor(emb, dtype=torch.bfloat16).to(device) for emb in embeddings]
    
    # Generate outputs
    outputs = model.generate(
        input_ids=batch_input_ids,
        domain_embeddings=batch_embs_tensor,
        max_new_tokens=100,
        eos_token_id=[128009],  # eot_id: 128009
        pad_token_id=tokenizer.eos_token_id,
        repetition_penalty=repetition_penalty,
        do_sample=True,
        temperature=temperature,
    )
    
    # Decode outputs
    results = []
    for j, output in enumerate(outputs):
        prompt_length = prompt_lengths[j]
        result = tokenizer.decode(output[prompt_length:], skip_special_tokens=True)
        results.append(result)
    
    return results

def batch_pair_inference(model, tokenizer, embeddings_i, embeddings_j, device, task="commonality"):
    """
    Run pair inference in batch mode.
    
    Args:
        model: The model to use for inference
        tokenizer: The tokenizer for the model
        embeddings_i: List of first embeddings for each pair
        embeddings_j: List of second embeddings for each pair
        device: Device to run inference on (cuda or cpu)
        task: Type of comparison task (commonality or difference)
                
    Returns:
        List of generated outputs
    """
    assert len(embeddings_i) == len(embeddings_j), "Number of first embeddings must match number of second embeddings"
    
    # Prepare inputs for each item in the batch
    input_ids_list = []
    for i in range(len(embeddings_i)):
        if task == "commonality":
            chat = [
                {"role": "user", "content": "List five commonalities between the first abstract <|reserved_special_token_0|> and the second abstract <|reserved_special_token_0|>"},
            ]
        elif task == "difference":
            chat = [
                {"role": "user", "content": "List five differences between the first abstract <|reserved_special_token_0|> and the second abstract <|reserved_special_token_0|>"},
            ]
            
        result = tokenizer.apply_chat_template(chat, return_tensors='pt', add_generation_prompt=True)
        input_ids = (result.input_ids if hasattr(result, 'input_ids') else result).to(device)
        input_ids_list.append(input_ids)

    # Get max length for padding
    max_length = max(ids.shape[1] for ids in input_ids_list)
    
    # Pad all inputs to max length
    padded_inputs = []
    prompt_lengths = []
    for input_ids in input_ids_list:
        prompt_length = input_ids.shape[1]
        prompt_lengths.append(prompt_length)
        
        # Pad to max length
        padding_length = max_length - prompt_length
        if padding_length > 0:
            padding = torch.full((1, padding_length), tokenizer.pad_token_id, dtype=torch.long, device=device)
            padded_input = torch.cat([input_ids, padding], dim=1)
        else:
            padded_input = input_ids
        
        padded_inputs.append(padded_input)
    
    # Stack all inputs into a batch
    batch_input_ids = torch.cat(padded_inputs, dim=0)
    
    # Convert embeddings to tensor pairs
    batch_embs_pairs = []
    for i in range(len(embeddings_i)):
        emb_i_tensor = torch.tensor(embeddings_i[i], dtype=torch.bfloat16).to(device)
        emb_j_tensor = torch.tensor(embeddings_j[i], dtype=torch.bfloat16).to(device)
        batch_embs_pairs.append(emb_i_tensor)
        batch_embs_pairs.append(emb_j_tensor)
    
    # Generate outputs
    outputs = model.generate(
        input_ids=batch_input_ids,
        domain_embeddings=batch_embs_pairs,
        max_length=512,
        eos_token_id=[128009],  # eot_id: 128009
        pad_token_id=tokenizer.eos_token_id
    )
    
    # Decode outputs
    results = []
    for j, output in enumerate(outputs):
        prompt_length = prompt_lengths[j]
        result = tokenizer.decode(output[prompt_length:], skip_special_tokens=True)
        results.append(result)
    
    return results