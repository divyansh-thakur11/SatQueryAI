import json
import os
import torch
from collections import defaultdict
from typing import Dict, Any

def evaluate_model(model, dataloader, device) -> Dict[str, Any]:
    model.eval()
    
    total = 0
    correct = 0
    q_type_correct = defaultdict(int)
    q_type_total = defaultdict(int)
    
    # We track OOV/unknowns by checking how often the model predicts an <UNK> index
    # or how often ground truth is <UNK> (index 1 if using typical mapping, or -1)
    unknown_predictions = 0
    
    with torch.no_grad():
        for t1, t2, questions, lengths, answers, q_types in dataloader:
            t1 = t1.to(device)
            t2 = t2.to(device)
            questions = questions.to(device)
            answers = answers.to(device)
            
            logits = model(t1, t2, questions, lengths)
            preds = torch.argmax(logits, dim=1)
            
            for i in range(len(preds)):
                pred = preds[i].item()
                truth = answers[i].item()
                qtype = q_types[i]
                
                total += 1
                q_type_total[qtype] += 1
                
                if pred == truth:
                    correct += 1
                    q_type_correct[qtype] += 1
                    
                if pred == 1: # Assuming index 1 is UNK
                    unknown_predictions += 1

    overall_acc = correct / total if total > 0 else 0.0
    
    per_qtype_acc = {}
    for qtype in q_type_total:
        per_qtype_acc[qtype] = q_type_correct[qtype] / q_type_total[qtype]
        
    return {
        "overall_accuracy": overall_acc,
        "exact_match_accuracy": overall_acc, # In classification, these are the same
        "evaluated_samples": total,
        "unknown_predictions": unknown_predictions,
        "per_question_type_accuracy": per_qtype_acc
    }

def save_evaluation_report(metrics: Dict[str, Any], report_path: str, metadata: Dict[str, Any]):
    os.makedirs(os.path.dirname(report_path), exist_ok=True)
    
    report = {
        "metrics": metrics,
        "metadata": metadata
    }
    
    with open(report_path, 'w') as f:
        json.dump(report, f, indent=2)

if __name__ == "__main__":
    # Standalone evaluation logic would go here
    print("Standalone evaluation requires a trained checkpoint and dataset.")
