# Cattle Mounting Detection via Retrieval-Augmented Vision-Language Reasoning

Code and sample data for detecting cattle mounting behavior (Normal / Mounting) with a Retrieval-Augmented Generation (RAG) pipeline:

1. Retrieval — encode each video with VideoMAE (16 uniform frames) and find the most similar reference video
   by cosine similarity to retrieve its binary behavioral label and corresponding behavioral description.
   
2. Reasoning — feed the query video (16 uniform frames) and the retrieved label and description,
   combined into a single contextual text string, to Qwen3-VL-4B-Thinking-FP8 (served with vLLM) to output reason and result.

The full video dataset used in this study is not included in this repository due to AI-Hub's data redistribution restrictions. The repository provides the inference code, reference annotations, and experimental results. The directory structure below illustrates the expected local dataset organization.

Before running the inference scripts, users must prepare their own video dataset using legally obtained source recordings.
Prepare temporally segmented and spatially cropped video clips.
Place the reference video clips in datasets/videos/.
Place the evaluation video clips in datasets/val/mounting/ or datasets/val/normal/, according to their behavioral labels.
Ensure that the reference video filenames match the corresponding entries in datasets/train_video_reason_annotation.json. 

The directory structure represents the expected local dataset organization rather than video files distributed through this repository.

# Structure

```
├── datasets/
│   ├── train_video_reason_annotation.json  # reference DB annotations
│   ├── videos/                             # local reference videos (not included)
│   └── val/                                # local validation clips (not included)
│       ├── mounting/                       
│       └── normal/                         
├── weights/
│   └── Qwen3-VL-4B-Thinking-FP8/          # VLM weight
├── test_rag.py                            # RAG inference pipeline
├── test.py                                # VLM Only inference
├── test_text_only.py                      
├── result.json                            # VLM Only mounting
├── result_rag.json                        # RAG VLM mounting
├── result_normal.json                     # VLM Only normal
├── result_rag_normal.json                 # RAG + VLM normal
└── requirements.txt                       

```

# Technical Implementation Details

1. VideoMAE-based video embedding

```
def get_video_embedding(video_path):
    """VideoMAE를 사용해 영상 특징 추출"""
    # 비디오 로드 및 16프레임 샘플링
    rgb, audio, info = read_video(video_path, pts_unit='sec')
    
    # 균등 간격으로 16개 프레임 선택
    indices = torch.linspace(0, rgb.size(0) - 1, 16).long()
    video_frames = rgb[indices]
    
    # VideoMAE로 특징 추출
    with torch.no_grad():
        outputs = retriever_model(**inputs.to(device))
        video_emb = outputs.last_hidden_state.mean(dim=1)
    
    # L2 정규화
    video_emb = video_emb / video_emb.norm(p=2, dim=-1, keepdim=True)
    return video_emb
```

2. RAG-based similar video search

```
def rag_inference(new_video_path, database_matrix):
    """가장 유사한 영상 검색"""
    query_emb = get_video_embedding(new_video_path)
    similarity = torch.mm(query_emb, database_matrix.t())
    scores, indices = torch.topk(similarity, k=1)
    return indices[0].item()
```

3. Context-Augmented 프롬프트 구성
```
# The label and description of the Top-1 retrieved reference are obtained from datasets/train_video_reason_annotation.json by matching the reference video filename. The value of the corresponding gpt turn in conversations is extracted as retrieved_context. This string explicitly contains the behavioral label (Answer: YES for Mounting or Answer: NO for Normal) and the corresponding behavioral description (Reason: ...).

An example of a reference annotation is shown below:
[
  {
    "video": "./datasets/videos/crop001.mp4",
    "conversations": [
      {
        "from": "human",
        "value": "<video>\nBased on an analysis of the video focusing on the cows' behavior, was there any mounting behavior?\nOptions:\n(A) YES— At least one cow mounts another cow.\n(B) NO—No cow mounting behavior is observed.\n"
      },
      {
        "from": "gpt",
        "value": "Answer: YES\nReason: Three cows are interacting closely; one cow clearly mounts another by positioning its front legs on the back of the other cow. The cow in question has lifted its front legs and placed them on the hindquarters of another cow, which is a clear sign of mounting behavior."
      }
    ]
  }
]


# RAG 적용 시 프롬프트
user_msg = (
    f"Context: I found a similar historical video which was described as follows: "
    f"\"{retrieved_context}\"\n\n"
    "Task: Based on the visual content of the provided video and the context above, "
    "analyze whether the cow's behavior is Normal or mounting. "
    "Provide a reasoning and conclude with 'Status: Normal' or 'Status: Mounting'."
)
```

# Setup & run

Model: Qwen3-VL-4B-Thinking-FP8
Inference Settings: temperature=0.2, max_tokens=5120, repetition_penalty=1.1
Video Processing: 16 uniformly sampled frames per video

NVIDIA GPU (CUDA 13, tested on RTX 4070 Ti SUPER 16 GB), Python 3.10+.

pip install torch torchvision transformers vllm qwen-vl-utils

python test_rag.py     # run RAG pipeline

python test.py         # run VLM only


# References
- Qwen-VL: A Versatile Vision-Language Model for Understanding, Localization, Text Reading, and Beyond
- VideoMAE: Masked Autoencoders are Data-Efficient Learners for Self-Supervised Video Pre-Training
- Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks

