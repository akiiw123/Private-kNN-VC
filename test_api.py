
from knnvc_api import PrivateKnnVC

model = PrivateKnnVC(
    device="cuda",
    dur_w=0.3,
    n_clusters=16
)

for i in range(4):
    print(f"正在测试目标说话人 {i}...")

    result = model.anonymize_file(
        input_path="experiment_results/Chinese/Chinese-original.wav",
        output_path=f"experiment_results/api_test_{i}.wav",
        target_idx=i
    )

    print(f"目标说话人 {i} 完成：{result}")

print("四个目标说话人全部测试完成！")
