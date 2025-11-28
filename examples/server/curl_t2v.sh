curl -X POST "http://localhost:6000/generate" \
     -H "Content-Type: application/json" \
     -d '{
           "task": "t2v-A14B",
           "prompt": "Two anthropomorphic cats in comfy boxing gear and bright gloves fight intensely on a spotlighted stage.",
           "sample_steps": 10,
           "base_seed": 0,
           "save_disk_path": "test_t2v.mp4",
           "size": "1280*720"
         }'
