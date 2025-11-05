"""
L1 Norm and Frobenius Norm
Complete implementation with visualizations and examples
"""

import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import scipy.linalg as la

print("="*70)
print("L1 NORM AND FROBENIUS NORM")
print("="*70)

# ============================================================================
# PART 1: DEFINITIONS
# ============================================================================

print("\n" + "="*70)
print("DEFINITIONS")
print("="*70)

print("\n1. L1 NORM (Manhattan Norm)")
print("   For vectors: ||x||1 = sum|xi|")
print("   For matrices: ||A||1 = max_j(sumi|aij|) [max column sum]")

print("\n2. FROBENIUS NORM (Matrix L2 Norm)")
print("   ||A||_F = SQRT(sumij aij^2)")
print("   Alternative: ||A||_F = SQRT(trace(A^TA))")
print("   Note: This is like treating the matrix as a long vector!")

# ============================================================================
# Define norm functions
# ============================================================================

def L1_norm_vector(x):
    """L1 norm of a vector: sum of absolute values"""
    return np.sum(np.abs(x))

def L1_norm_matrix(A):
    """L1 norm of a matrix: max column sum (induced norm)"""
    return np.max(np.sum(np.abs(A), axis=0))

def frobenius_norm(A):
    """Frobenius norm of a matrix: sqrt of sum of squared elements"""
    return np.sqrt(np.sum(A**2))

def frobenius_norm_trace(A):
    """Frobenius norm using trace formula"""
    return np.sqrt(np.trace(A.T @ A))

# ============================================================================
# PART 2: EXAMPLES WITH YOUR VECTOR
# ============================================================================

print("\n" + "="*70)
print("EXAMPLES WITH VECTOR [3, 4, 3, 1]")
print("="*70)

# Your vector
x = np.array([3, 4, 3, 1])
A = x.reshape(2, 2)

print(f"\nVector x = {x}")
print(f"\nMatrix A = \n{A}")

# Compute L1 norms
x_L1 = L1_norm_vector(x)
A_L1 = L1_norm_matrix(A)

print("\n" + "-"*70)
print("L1 NORM CALCULATIONS")
print("-"*70)

print(f"\nVector L1 norm:")
print(f"  ||x||1 = |3| + |4| + |3| + |1|")
print(f"  ||x||1 = 3 + 4 + 3 + 1")
print(f"  ||x||1 = {x_L1}")

print(f"\nMatrix L1 norm (induced):")
print(f"  Column 1: |3| + |3| = {np.sum(np.abs(A[:, 0]))}")
print(f"  Column 2: |4| + |1| = {np.sum(np.abs(A[:, 1]))}")
print(f"  ||A||₁ = max(6, 5) = {A_L1}")

# Compute Frobenius norms
A_frob = frobenius_norm(A)
A_frob_trace = frobenius_norm_trace(A)

print("\n" + "-"*70)
print("FROBENIUS NORM CALCULATIONS")
print("-"*70)

print(f"\nFrobenius norm (element-wise):")
print(f"  ||A||_F = SQRT(3² + 4² + 3² + 1²)")
print(f"  ||A||_F = SQRT(9 + 16 + 9 + 1)")
print(f"  ||A||_F = SQRT35")
print(f"  ||A||_F = {A_frob:.6f}")

print(f"\nFrobenius norm (trace formula):")
print(f"  AᵀA = \n{A.T @ A}")
print(f"  trace(AᵀA) = {np.trace(A.T @ A)}")
print(f"  ||A||_F = SQRT{np.trace(A.T @ A)} = {A_frob_trace:.6f}")

print(f"\n✓ Both methods give same result: {A_frob:.6f}")

# Key insight
print("\n" + "-"*70)
print("KEY INSIGHT")
print("-"*70)
print(f"\nIf we treat matrix A as a vector by flattening:")
print(f"  A flattened = {A.flatten()}")
print(f"  ||A||_F = L2 norm of flattened A = {np.linalg.norm(A.flatten()):.6f}")
print(f"  This equals the Frobenius norm! ✓")

# ============================================================================
# PART 3: COMPARISON
# ============================================================================

print("\n" + "="*70)
print("COMPARISON: L1 VS FROBENIUS")
print("="*70)

print(f"\nFor matrix A = [[3, 4], [3, 1]]:")
print(f"  ||A||₁ (induced)  = {A_L1:.6f}  (max column sum)")
print(f"  ||A||_F           = {A_frob:.6f}  (SQRT sum of squares)")

print(f"\nRatio: ||A||_F / ||A||₁ = {A_frob/A_L1:.6f}")

# ============================================================================
# PART 4: MORE EXAMPLES
# ============================================================================

print("\n" + "="*70)
print("MORE EXAMPLES")
print("="*70)

test_matrices = [
    ("Identity 2×2", np.eye(2)),
    ("Ones 2×2", np.ones((2, 2))),
    ("Diagonal", np.diag([2, 3])),
    ("Random", np.array([[1, 2], [3, 4]]))
]

for name, matrix in test_matrices:
    L1 = L1_norm_matrix(matrix)
    frob = frobenius_norm(matrix)
    print(f"\n{name}:")
    print(f"  Matrix:\n{matrix}")
    print(f"  L1 norm:        {L1:.4f}")
    print(f"  Frobenius norm: {frob:.4f}")

# ============================================================================
# PART 5: VISUALIZATIONS
# ============================================================================

print("\n" + "="*70)
print("CREATING VISUALIZATIONS...")
print("="*70)

fig = plt.figure(figsize=(20, 12))
fig.suptitle('L1 Norm and Frobenius Norm Comparison', fontsize=18, fontweight='bold')

# ============================================================================
# Plot 1: 2D unit balls - L1 diamond
# ============================================================================
ax1 = plt.subplot(2, 4, 1)

# L1 unit ball (diamond)
L1_x = np.concatenate([
    np.linspace(0, 1, 250),
    np.linspace(1, 0, 250),
    np.linspace(0, -1, 250),
    np.linspace(-1, 0, 250)
])

L1_y = np.concatenate([
    np.linspace(1, 0, 250),
    np.linspace(0, -1, 250),
    np.linspace(-1, 0, 250),
    np.linspace(0, 1, 250)
])

ax1.plot(L1_x, L1_y, 'b-', linewidth=4, label='L1 unit ball')
ax1.fill(L1_x, L1_y, alpha=0.3, color='blue')
ax1.plot(0, 0, 'ro', markersize=12, label='Origin')

# Vertices
ax1.plot([1, 0, -1, 0], [0, 1, 0, -1], 'ko', markersize=10)

ax1.grid(True, alpha=0.3)
ax1.set_xlabel('x₁', fontsize=12)
ax1.set_ylabel('x₂', fontsize=12)
ax1.set_title('L1 Unit Ball (2D)\n||x||₁ = 1 (Diamond)', fontsize=12, fontweight='bold')
ax1.legend()
ax1.axis('equal')
ax1.set_xlim(-1.5, 1.5)
ax1.set_ylim(-1.5, 1.5)

# ============================================================================
# Plot 2: 2D unit balls - Frobenius (circle, like L2)
# ============================================================================
ax2 = plt.subplot(2, 4, 2)

# Frobenius = L2 for vectors
theta = np.linspace(0, 2*np.pi, 1000)
frob_x = np.cos(theta)
frob_y = np.sin(theta)

ax2.plot(frob_x, frob_y, 'g-', linewidth=4, label='Frobenius/L2 unit ball')
ax2.fill(frob_x, frob_y, alpha=0.3, color='green')
ax2.plot(0, 0, 'ro', markersize=12, label='Origin')

ax2.grid(True, alpha=0.3)
ax2.set_xlabel('x₁', fontsize=12)
ax2.set_ylabel('x₂', fontsize=12)
ax2.set_title('Frobenius Unit Ball (2D)\n||x||_F = 1 (Circle)', fontsize=12, fontweight='bold')
ax2.legend()
ax2.axis('equal')
ax2.set_xlim(-1.5, 1.5)
ax2.set_ylim(-1.5, 1.5)

# ============================================================================
# Plot 3: Comparison overlay
# ============================================================================
ax3 = plt.subplot(2, 4, 3)

ax3.plot(L1_x, L1_y, 'b-', linewidth=3, label='L1 (Diamond)', alpha=0.8)
ax3.fill(L1_x, L1_y, alpha=0.2, color='blue')

ax3.plot(frob_x, frob_y, 'g-', linewidth=3, label='Frobenius (Circle)', alpha=0.8)
ax3.fill(frob_x, frob_y, alpha=0.2, color='green')

ax3.plot(0, 0, 'ro', markersize=12, label='Origin')

ax3.grid(True, alpha=0.3)
ax3.set_xlabel('x₁', fontsize=12)
ax3.set_ylabel('x₂', fontsize=12)
ax3.set_title('L1 vs Frobenius Comparison\nDiamond vs Circle', fontsize=12, fontweight='bold')
ax3.legend()
ax3.axis('equal')
ax3.set_xlim(-1.5, 1.5)
ax3.set_ylim(-1.5, 1.5)

# ============================================================================
# Plot 4: Your specific vector centered unit balls
# ============================================================================
ax4 = plt.subplot(2, 4, 4)

x_center = x[:2]  # [3, 4]

# L1 diamond centered at (3, 4)
L1_x_shifted = L1_x + x_center[0]
L1_y_shifted = L1_y + x_center[1]

ax4.plot(L1_x_shifted, L1_y_shifted, 'b-', linewidth=3, label='L1', alpha=0.8)
ax4.fill(L1_x_shifted, L1_y_shifted, alpha=0.2, color='blue')

# Frobenius circle centered at (3, 4)
frob_x_shifted = frob_x + x_center[0]
frob_y_shifted = frob_y + x_center[1]

ax4.plot(frob_x_shifted, frob_y_shifted, 'g-', linewidth=3, label='Frobenius', alpha=0.8)
ax4.fill(frob_x_shifted, frob_y_shifted, alpha=0.2, color='green')

ax4.plot(x_center[0], x_center[1], 'ro', markersize=12, label=f'Center ({x_center[0]}, {x_center[1]})')

ax4.grid(True, alpha=0.3)
ax4.set_xlabel('x₁', fontsize=12)
ax4.set_ylabel('x₂', fontsize=12)
ax4.set_title(f'Unit Balls at Your Point\nCentered at ({x_center[0]}, {x_center[1]})', 
             fontsize=12, fontweight='bold')
ax4.legend()
ax4.axis('equal')

# ============================================================================
# Plot 5: Bar chart comparison for different matrices
# ============================================================================
ax5 = plt.subplot(2, 4, 5)

matrices_names = ['Your\nMatrix', 'Identity\n2×2', 'Ones\n2×2', 'Diagonal\n[2,3]']
L1_values = []
frob_values = []

test_mats = [A, np.eye(2), np.ones((2, 2)), np.diag([2, 3])]

for mat in test_mats:
    L1_values.append(L1_norm_matrix(mat))
    frob_values.append(frobenius_norm(mat))

x_pos = np.arange(len(matrices_names))
width = 0.35

bars1 = ax5.bar(x_pos - width/2, L1_values, width, label='L1 Norm', 
                color='blue', alpha=0.7, edgecolor='black')
bars2 = ax5.bar(x_pos + width/2, frob_values, width, label='Frobenius Norm', 
                color='green', alpha=0.7, edgecolor='black')

# Add value labels
for bars in [bars1, bars2]:
    for bar in bars:
        height = bar.get_height()
        ax5.text(bar.get_x() + bar.get_width()/2., height,
                f'{height:.2f}',
                ha='center', va='bottom', fontsize=9, fontweight='bold')

ax5.set_ylabel('Norm Value', fontsize=12)
ax5.set_title('L1 vs Frobenius: Different Matrices', fontsize=12, fontweight='bold')
ax5.set_xticks(x_pos)
ax5.set_xticklabels(matrices_names)
ax5.legend()
ax5.grid(True, alpha=0.3, axis='y')

# ============================================================================
# Plot 6: How Frobenius is computed (visual)
# ============================================================================
ax6 = plt.subplot(2, 4, 6)

# Show the matrix elements as colored squares
matrix_display = A.copy()
im = ax6.imshow(matrix_display, cmap='RdYlGn', aspect='auto', interpolation='nearest')

# Add text annotations
for i in range(2):
    for j in range(2):
        value = matrix_display[i, j]
        squared = value**2
        ax6.text(j, i, f'{value}\n({value}²={squared})', 
                ha='center', va='center', fontsize=14, fontweight='bold',
                bbox=dict(boxstyle='round', facecolor='white', alpha=0.7))

ax6.set_xticks([0, 1])
ax6.set_yticks([0, 1])
ax6.set_xticklabels(['Col 1', 'Col 2'])
ax6.set_yticklabels(['Row 1', 'Row 2'])
ax6.set_title(f'Frobenius: Square Each Element\nSQRT(9+16+9+1) = SQRT35 = {A_frob:.3f}', 
             fontsize=12, fontweight='bold')

# ============================================================================
# Plot 7: How L1 is computed (visual)
# ============================================================================
ax7 = plt.subplot(2, 4, 7)

# Show column sums
col_sums = np.sum(np.abs(A), axis=0)
colors = ['lightblue', 'lightcoral']
bars = ax7.bar(['Column 1', 'Column 2'], col_sums, color=colors, 
               alpha=0.7, edgecolor='black', linewidth=2)

# Add value labels
for bar, val in zip(bars, col_sums):
    height = bar.get_height()
    ax7.text(bar.get_x() + bar.get_width()/2., height,
            f'{val:.0f}',
            ha='center', va='bottom', fontsize=16, fontweight='bold')
    
    # Show which elements contribute
    if bar.get_x() < 1:  # Column 1
        ax7.text(bar.get_x() + bar.get_width()/2., height/2,
                f'|3|+|3|', ha='center', va='center', fontsize=12)
    else:  # Column 2
        ax7.text(bar.get_x() + bar.get_width()/2., height/2,
                f'|4|+|1|', ha='center', va='center', fontsize=12)

ax7.set_ylabel('Column Sum', fontsize=12)
ax7.set_title(f'L1: Max Column Sum\nmax(6, 5) = {A_L1:.0f}', 
             fontsize=12, fontweight='bold')
ax7.set_ylim(0, 8)
ax7.grid(True, alpha=0.3, axis='y')

# Highlight the max
max_idx = np.argmax(col_sums)
bars[max_idx].set_linewidth(4)
bars[max_idx].set_edgecolor('red')

# ============================================================================
# Plot 8: 3D visualization - L1 octahedron
# ============================================================================
ax8 = plt.subplot(2, 4, 8, projection='3d')

# L1 unit ball in 3D is an octahedron
vertices_oct = np.array([
    [1, 0, 0],   # Right
    [-1, 0, 0],  # Left  
    [0, 1, 0],   # Top
    [0, -1, 0],  # Bottom
    [0, 0, 1],   # Front
    [0, 0, -1]   # Back
])

# Draw edges
edges = [
    [0, 2], [0, 3], [0, 4], [0, 5],
    [1, 2], [1, 3], [1, 4], [1, 5],
    [2, 4], [2, 5], [3, 4], [3, 5]
]

for edge in edges:
    points = vertices_oct[edge]
    ax8.plot3D(*points.T, 'b-', linewidth=2)

ax8.scatter(vertices_oct[:, 0], vertices_oct[:, 1], vertices_oct[:, 2],
           c='blue', s=100, marker='o')
ax8.scatter([0], [0], [0], c='red', s=150, marker='o')

ax8.set_xlabel('x₁', fontsize=10)
ax8.set_ylabel('x₂', fontsize=10)
ax8.set_zlabel('x₃', fontsize=10)
ax8.set_title('L1 Unit Ball (3D)\nOctahedron', fontsize=12, fontweight='bold')
ax8.set_xlim([-1.5, 1.5])
ax8.set_ylim([-1.5, 1.5])
ax8.set_zlim([-1.5, 1.5])

plt.tight_layout()
plt.savefig('L1_Frobenius_comparison.png', dpi=300, bbox_inches='tight')
print("✓ Saved: L1_Frobenius_comparison.png")



# ============================================================================
# PART 6: SUMMARY
# ============================================================================

print("\n" + "="*70)
print("SUMMARY")
print("="*70)

print(f"""
For your vector [3, 4, 3, 1] reshaped as matrix:
  [[3, 4],
   [3, 1]]

L1 Norm (Induced):
  • Max column sum: max(6, 5) = 6
  • Measures maximum stretching
  • Operator norm

Frobenius Norm:
  • SQRT(3²+4²+3²+1²) = SQRT35 = {A_frob:.6f}
  • Element-wise norm
  • Like L2 norm of flattened matrix

Key Relationship:
  Frobenius norm = L2 norm of flattened matrix
  ||A||_F = ||flatten(A)||₂

Both norms satisfy:
  1. ||A|| ≥ 0 (non-negative)
  2. ||αA|| = |α|||A|| (homogeneous)
  3. ||A + B|| ≤ ||A|| + ||B|| (triangle inequality)
  4. ||A|| = 0 ⟺ A = 0 (zero matrix)
""")

print("\n" + "="*70)
print("FILES CREATED")
print("="*70)
print("  ✓ L1_Frobenius_comparison.png")


print("\n" + "="*70)
print("DONE!")
print("="*70)

plt.show()
