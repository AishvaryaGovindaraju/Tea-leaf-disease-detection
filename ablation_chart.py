import matplotlib.pyplot as plt
variants = ['Baseline (26 features)', '+ Curation & Balancing', '+ 4 New Features (30 total)']
acc = [87.5, 91.5, 90.52]  # Your numbers
f1 = [0.88, 0.91, 0.91]
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
ax1.bar(variants, acc, color=['red', 'orange', 'green'])
ax1.set_title("Ablation: Accuracy (%)")
ax1.set_ylabel("Accuracy")
ax1.set_ylim(85, 95)
for i, v in enumerate(acc): ax1.text(i, v + 0.2, f"{v}%", ha='center')
ax2.bar(variants, f1, color=['red', 'orange', 'green'])
ax2.set_title("Ablation: Macro-F1")
ax2.set_ylabel("F1")
ax2.set_ylim(0.85, 0.95)
for i, v in enumerate(f1): ax2.text(i, v + 0.005, f"{v:.2f}", ha='center')
plt.tight_layout()
plt.savefig("fig5_ablation.png", dpi=300, bbox_inches='tight')
plt.show()
print("fig5_ablation.png saved!")