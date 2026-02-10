import networkx as nx
import matplotlib.pyplot as plt
import numpy as np
from typing import Dict
from collections import defaultdict
import tkinter as tk
from tkinter import ttk, messagebox
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import threading
import time

class OptimizedNetworkSimulation:
    def __init__(self):
        self.G = nx.Graph()
        
    def simulate_network(self, nodes: int = 100, time_steps: int = 50, 
                        p: float = 0.3, q: float = 0.3) -> Dict:
        """Optimized network simulation"""
        self.G.clear()
        self.G.add_nodes_from(range(nodes))
        
        # Generate all possible connections in batch
        expected_edges = int(nodes * p * time_steps)
        expected_edges = min(expected_edges, nodes * (nodes - 1) // 2)
        
        # Generate random connections
        random_edges = set()
        attempts = 0
        max_attempts = expected_edges * 3  # Prevent infinite loop
        
        while len(random_edges) < expected_edges and attempts < max_attempts:
            source = np.random.randint(0, nodes)
            target = np.random.randint(0, nodes)
            if source != target:
                random_edges.add((min(source, target), max(source, target)))
            attempts += 1
        
        # Add edges in batch
        self.G.add_edges_from(random_edges)
        
        # Handle friend-of-friend connections
        friend_of_friend_edges = set()
        for source, target in random_edges:
            if np.random.random() < q:
                neighbors = list(self.G.neighbors(target))
                if neighbors:
                    neighbor = np.random.choice(neighbors)
                    if neighbor != source:
                        friend_of_friend_edges.add((min(source, neighbor), 
                                                  max(source, neighbor)))
        
        # Add friend-of-friend edges in batch
        self.G.add_edges_from(friend_of_friend_edges)
        
        # Calculate statistics
        degrees = [d for _, d in self.G.degree()]
        clustering_coeffs = nx.clustering(self.G)
        
        # Use defaultdict to optimize degree distribution calculation
        degree_dist = defaultdict(int)
        for d in degrees:
            degree_dist[d] += 1
        
        degree_dist = [(k, v/nodes) for k, v in sorted(degree_dist.items())]
        
        # Use zip to optimize clustering coefficient and degree mapping
        clustering_vs_degree = list(zip(degrees, clustering_coeffs.values()))
        
        return {
            'avg_degree': np.mean(degrees),
            'max_degree': max(degrees),
            'avg_clustering': np.mean(list(clustering_coeffs.values())),
            'degree_distribution': degree_dist,
            'clustering_vs_degree': clustering_vs_degree,
            'edge_count': self.G.number_of_edges()
        }

class NetworkSimulationGUI:
    def __init__(self):
        self.root = tk.Tk()
        self.root.title("Network Simulation (Optimized)")
        self.simulator = OptimizedNetworkSimulation()
        
        # Create main frame
        main_frame = ttk.Frame(self.root)
        main_frame.grid(row=0, column=0, sticky="nsew")
        
        # Parameters frame
        param_frame = ttk.LabelFrame(main_frame, text="Parameters", padding="10")
        param_frame.grid(row=0, column=0, padx=10, pady=5, sticky="nsew")
        
        # Number of nodes
        ttk.Label(param_frame, text="Number of Nodes:").grid(row=0, column=0, sticky="w")
        self.nodes_var = tk.StringVar(value="1000")
        ttk.Entry(param_frame, textvariable=self.nodes_var).grid(row=0, column=1)
        
        # Number of time steps
        ttk.Label(param_frame, text="Time Steps:").grid(row=1, column=0, sticky="w")
        self.steps_var = tk.StringVar(value="50")
        ttk.Entry(param_frame, textvariable=self.steps_var).grid(row=1, column=1)
        
        # Probability parameters
        ttk.Label(param_frame, text="Connection Probability (p):").grid(row=2, column=0, sticky="w")
        self.p_var = tk.StringVar(value="0.3")
        ttk.Entry(param_frame, textvariable=self.p_var).grid(row=2, column=1)
        
        ttk.Label(param_frame, text="Friend Connection Probability (q):").grid(row=3, column=0, sticky="w")
        self.q_var = tk.StringVar(value="0.3")
        ttk.Entry(param_frame, textvariable=self.q_var).grid(row=3, column=1)
        
        # Progress bar
        self.progress_var = tk.DoubleVar()
        self.progress = ttk.Progressbar(param_frame, variable=self.progress_var, 
                                      maximum=100, mode='determinate')
        self.progress.grid(row=4, column=0, columnspan=2, pady=5, sticky="ew")
        
        # Run button
        self.run_button = ttk.Button(param_frame, text="Run Simulation", 
                                   command=self.run_simulation_threaded)
        self.run_button.grid(row=5, column=0, columnspan=2, pady=10)
        
        # Create plots
        self.fig = plt.Figure(figsize=(12, 8))
        self.canvas = FigureCanvasTkAgg(self.fig, master=main_frame)
        self.canvas.get_tk_widget().grid(row=1, column=0, padx=10, pady=5)
        
        # Statistics label
        self.stats_var = tk.StringVar()
        ttk.Label(main_frame, textvariable=self.stats_var).grid(row=2, column=0, pady=5)
        
        # Configure grid weights
        self.root.grid_rowconfigure(0, weight=1)
        self.root.grid_columnconfigure(0, weight=1)
        main_frame.grid_rowconfigure(1, weight=1)
        main_frame.grid_columnconfigure(0, weight=1)
    
    def run_simulation_threaded(self):
        """Run simulation in a separate thread"""
        self.run_button.config(state='disabled')
        self.progress_var.set(0)
        
        thread = threading.Thread(target=self.run_simulation)
        thread.daemon = True
        thread.start()
    
    def run_simulation(self):
        """Run network simulation"""
        try:
            # Get parameters
            nodes = int(self.nodes_var.get())
            steps = int(self.steps_var.get())
            p = float(self.p_var.get())
            q = float(self.q_var.get())
            
            # Parameter validation
            if nodes <= 0 or steps <= 0:
                raise ValueError("Nodes and steps must be positive")
            if not (0 <= p <= 1) or not (0 <= q <= 1):
                raise ValueError("Probabilities must be between 0 and 1")
            
            # Update progress bar
            self.progress_var.set(20)
            
            # Run simulation
            start_time = time.time()
            results = self.simulator.simulate_network(nodes, steps, p, q)
            sim_time = time.time() - start_time
            
            self.progress_var.set(50)
            
            # Update statistics
            stats_text = (
                f"Simulation completed in {sim_time:.2f} seconds\n"
                f"Nodes: {nodes}, Edges: {results['edge_count']}\n"
                f"Average Degree: {results['avg_degree']:.2f}\n"
                f"Maximum Degree: {results['max_degree']}\n"
                f"Average Clustering: {results['avg_clustering']:.3f}"
            )
            self.stats_var.set(stats_text)
            
            # Update plots
            self.update_plots(results)
            
            self.progress_var.set(100)
            
        except ValueError as e:
            messagebox.showerror("Error", f"Invalid input: {str(e)}")
        except Exception as e:
            messagebox.showerror("Error", f"An error occurred: {str(e)}")
        finally:
            self.run_button.config(state='normal')
    
    def update_plots(self, results):
        """Update visualization plots"""
        self.fig.clear()
        
        # Degree distribution
        ax1 = self.fig.add_subplot(221)
        degrees, freqs = zip(*results['degree_distribution'])
        ax1.scatter(degrees, freqs, alpha=0.6)
        ax1.set_xlabel('Node Degree')
        ax1.set_ylabel('Frequency')
        ax1.set_title('Degree Distribution')
        
        # Log-scale degree distribution
        ax2 = self.fig.add_subplot(222)
        degrees = np.array(degrees)
        freqs = np.array(freqs)
        mask = freqs > 0  # Avoid log(0)
        ax2.scatter(np.log(degrees[mask]), np.log(freqs[mask]), alpha=0.6)
        ax2.set_xlabel('Log(Degree)')
        ax2.set_ylabel('Log(Frequency)')
        ax2.set_title('Log-Log Degree Distribution')
        
        # Relationship between clustering coefficient and degree
        ax3 = self.fig.add_subplot(223)
        degrees, coeffs = zip(*results['clustering_vs_degree'])
        ax3.scatter(degrees, coeffs, alpha=0.6)
        ax3.set_xlabel('Node Degree')
        ax3.set_ylabel('Clustering Coefficient')
        ax3.set_title('Clustering Coefficient vs Degree')
        
        # Network visualization
        ax4 = self.fig.add_subplot(224)
        if self.simulator.G.number_of_nodes() <= 1000:
            pos = nx.spring_layout(self.simulator.G, k=1/np.sqrt(self.simulator.G.number_of_nodes()))
            nx.draw(self.simulator.G, pos, ax=ax4, node_size=20, 
                   node_color='b', alpha=0.6, with_labels=False)
        else:
            ax4.text(0.5, 0.5, 'Network too large to visualize\nTry with fewer nodes', 
                    ha='center', va='center')
        ax4.set_title('Network Visualization')
        
        self.fig.tight_layout()
        self.canvas.draw()

    def run(self):
        """Run GUI application"""
        self.root.mainloop()

if __name__ == "__main__":
    app = NetworkSimulationGUI()
    app.run()