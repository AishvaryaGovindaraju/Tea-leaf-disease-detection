import matplotlib.pyplot as plt
classes = ['Algal Leaf Spot', 'Brown Blight', 'Gray Blight', 'Healthy', 'Red Leaf Spot']
sizes = [591] * 5  # Your balanced counts
colors = ['#AF7AC5','orange','#F7DC6F','#85929E','lime']
plt.figure(figsize=(6,6))
plt.pie(sizes, labels=classes, autopct='%1.0f%%', colors=colors, startangle=90)
plt.title("Dataset Distribution (Balanced, 591/Class)")
plt.axis('equal')
plt.savefig("fig8_dataset_pie.png", dpi=300, bbox_inches='tight')
plt.show()
print("fig8_dataset_pie.png saved!")