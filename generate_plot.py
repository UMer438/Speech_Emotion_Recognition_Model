
import matplotlib.pyplot as plt

def generate_plot():
    models = ['Random Forest', 'FCNN', 'Bi-GRU', 'GRU', 'LSTM', 'Simple RNN']
    accuracies = [90.62, 86.81, 72.40, 63.90, 47.00, 14.10]
    
    # Create the figure
    plt.figure(figsize=(10, 6))
    
    # Create bar chart
    bars = plt.bar(models, accuracies, color=['#2ca02c', '#1f77b4', '#ff7f0e', '#ffbb78', '#9467bd', '#d62728'])
    
    # Styling
    plt.ylabel('Test Accuracy (%)', fontsize=12)
    plt.title('Performance Comparison of All Implemented Models', fontsize=14)
    plt.ylim(0, 100)
    plt.grid(axis='y', linestyle='--', alpha=0.7)
    plt.xticks(rotation=45)
    
    # Add value labels
    for bar in bars:
        yval = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2, yval + 1, f'{yval}%', ha='center', va='bottom', fontweight='bold')
    
    # Save layout
    plt.tight_layout()
    plt.savefig('model_comparison.png', dpi=300)
    print("Graph saved successfully to model_comparison.png")

if __name__ == "__main__":
    try:
        generate_plot()
    except ImportError:
        print("Error: matplotlib is not installed. Please run 'pip install matplotlib' to generate the graph.")
    except Exception as e:
        print(f"An error occurred: {e}")
