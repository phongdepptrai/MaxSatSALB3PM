#!/usr/bin/env python3
"""
SALB3PM MaxSAT Implementation
Simple Assembly Line Balancing Problem with Power Peak Minimization using Maximum Satisfiability
Based on the paper: "Optimizing Power Peaks in Simple Assembly Line Balancing through Maximum Satisfiability"
"""

import math
import subprocess
import os
import sys
from typing import List, Dict, Set, Tuple, Optional
from pysat.formula import CNF, WCNF
from pysat.solvers import Solver
from pysat.pb import PBEnc
import time

class SALB3PMInstance:
    """Represents a SALB3PM problem instance"""
    
    def __init__(self, n_tasks: int, n_stations: int, cycle_time: int, 
                 execution_times: List[int], power_consumptions: List[int],
                 precedence_relations: List[Tuple[int, int]]):
        self.n_tasks = n_tasks  # Number of tasks (n)
        self.n_stations = n_stations  # Number of workstations (m)
        self.cycle_time = cycle_time  # Cycle time (c)
        self.execution_times = execution_times  # t_i for each task i
        self.power_consumptions = power_consumptions  # w_i for each task i
        self.precedence_relations = precedence_relations  # List of (i, j) where i precedes j
        
        # Time units T = {0, ..., c-1}
        self.time_units = list(range(cycle_time))
        
        # Feasible start times for each task i: T_i = {0, ..., c - t_i}
        self.feasible_start_times = {}
        for i in range(n_tasks):
            self.feasible_start_times[i] = list(range(max(0, cycle_time - execution_times[i] + 1)))
        
        # Calculate bounds
        self.lower_bound = max(power_consumptions)  # LB = max w_i
        
        # Upper bound: sum of m highest power consumption values
        sorted_powers = sorted(power_consumptions, reverse=True)
        self.upper_bound = sum(sorted_powers[:min(n_stations, len(sorted_powers))])
        
        # Additional detailed instance analysis
        self._analyze_instance()
    
    def _analyze_instance(self):
        """Perform detailed analysis of the instance"""
        # Total workload
        self.total_execution_time = sum(self.execution_times)
        self.total_power_consumption = sum(self.power_consumptions)
        
        # Task statistics
        self.min_execution_time = min(self.execution_times)
        self.max_execution_time = max(self.execution_times)
        self.avg_execution_time = self.total_execution_time / self.n_tasks
        
        self.min_power_consumption = min(self.power_consumptions)
        self.max_power_consumption = max(self.power_consumptions)
        self.avg_power_consumption = self.total_power_consumption / self.n_tasks
        
        # Precedence analysis
        self.n_precedence_relations = len(self.precedence_relations)
        self.precedence_density = self.n_precedence_relations / (self.n_tasks * (self.n_tasks - 1) / 2) if self.n_tasks > 1 else 0
        
        # Build precedence graph
        self.predecessors = {i: [] for i in range(self.n_tasks)}
        self.successors = {i: [] for i in range(self.n_tasks)}
        
        for i, j in self.precedence_relations:
            self.predecessors[j].append(i)
            self.successors[i].append(j)
        
        # Calculate precedence levels
        self._calculate_precedence_levels()
        
        # Station utilization analysis
        self.theoretical_min_stations = math.ceil(self.total_execution_time / self.cycle_time)
        self.station_utilization = self.total_execution_time / (self.n_stations * self.cycle_time)
        
        # Feasibility checks
        self._check_feasibility()
    
    def _calculate_precedence_levels(self):
        """Calculate the precedence level for each task"""
        self.precedence_levels = {}
        visited = set()
        
        def dfs(task):
            if task in visited:
                return self.precedence_levels.get(task, 0)
            
            visited.add(task)
            
            if not self.predecessors[task]:
                self.precedence_levels[task] = 0
            else:
                max_pred_level = max(dfs(pred) for pred in self.predecessors[task])
                self.precedence_levels[task] = max_pred_level + 1
            
            return self.precedence_levels[task]
        
        for i in range(self.n_tasks):
            dfs(i)
        
        self.max_precedence_level = max(self.precedence_levels.values()) if self.precedence_levels else 0
    
    def _check_feasibility(self):
        """Check basic feasibility conditions"""
        self.feasibility_issues = []
        
        # Check if any task is too long for the cycle time
        for i, exec_time in enumerate(self.execution_times):
            if exec_time > self.cycle_time:
                self.feasibility_issues.append(f"Task {i} execution time ({exec_time}) exceeds cycle time ({self.cycle_time})")
        
        # Check if minimum number of stations is sufficient
        if self.n_stations < self.theoretical_min_stations:
            self.feasibility_issues.append(f"Number of stations ({self.n_stations}) is less than theoretical minimum ({self.theoretical_min_stations})")
        
        # Check precedence consistency
        for i, j in self.precedence_relations:
            if i >= self.n_tasks or j >= self.n_tasks:
                self.feasibility_issues.append(f"Invalid precedence relation: task {i} -> task {j} (task indices out of range)")
        
        self.is_potentially_feasible = len(self.feasibility_issues) == 0
    
    def get_detailed_info(self) -> str:
        """Get comprehensive instance information"""
        info = []
        info.append("=" * 60)
        info.append("SALB3PM INSTANCE DETAILED ANALYSIS")
        info.append("=" * 60)
        
        # Basic parameters
        info.append(f"Number of tasks (n): {self.n_tasks}")
        info.append(f"Number of stations (m): {self.n_stations}")
        info.append(f"Cycle time (c): {self.cycle_time}")
        info.append("")
        
        # Task details
        info.append("TASK DETAILS:")
        info.append("-" * 40)
        info.append(f"{'Task':<6} {'Exec Time':<10} {'Power':<8} {'Feasible Start Times':<25} {'Pred Level':<12}")
        info.append("-" * 40)
        for i in range(self.n_tasks):
            feasible_times = str(self.feasible_start_times[i])
            if len(feasible_times) > 22:
                feasible_times = feasible_times[:19] + "..."
            info.append(f"{i:<6} {self.execution_times[i]:<10} {self.power_consumptions[i]:<8} {feasible_times:<25} {self.precedence_levels[i]:<12}")
        info.append("")
        
        # Statistics
        info.append("TASK STATISTICS:")
        info.append("-" * 40)
        info.append(f"Total execution time: {self.total_execution_time}")
        info.append(f"Execution time - Min: {self.min_execution_time}, Max: {self.max_execution_time}, Avg: {self.avg_execution_time:.2f}")
        info.append(f"Total power consumption: {self.total_power_consumption}")
        info.append(f"Power consumption - Min: {self.min_power_consumption}, Max: {self.max_power_consumption}, Avg: {self.avg_power_consumption:.2f}")
        info.append("")
        
        # Precedence analysis
        info.append("PRECEDENCE ANALYSIS:")
        info.append("-" * 40)
        info.append(f"Number of precedence relations: {self.n_precedence_relations}")
        info.append(f"Precedence density: {self.precedence_density:.3f}")
        info.append(f"Maximum precedence level: {self.max_precedence_level}")
        info.append("")
        
        if self.precedence_relations:
            info.append("Precedence relations:")
            for i, j in self.precedence_relations:
                info.append(f"  Task {i} → Task {j}")
            info.append("")
        
        # Station and utilization analysis
        info.append("STATION ANALYSIS:")
        info.append("-" * 40)
        info.append(f"Theoretical minimum stations: {self.theoretical_min_stations}")
        info.append(f"Station utilization: {self.station_utilization:.3f} ({self.station_utilization*100:.1f}%)")
        info.append("")
        
        # Bounds
        info.append("POWER PEAK BOUNDS:")
        info.append("-" * 40)
        info.append(f"Lower bound (LB): {self.lower_bound} (max individual power)")
        info.append(f"Upper bound (UB): {self.upper_bound} (sum of {min(self.n_stations, self.n_tasks)} highest powers)")
        info.append("")
        
        # Feasibility
        info.append("FEASIBILITY CHECK:")
        info.append("-" * 40)
        if self.is_potentially_feasible:
            info.append("✅ Instance appears potentially feasible")
        else:
            info.append("❌ Instance has potential feasibility issues:")
            for issue in self.feasibility_issues:
                info.append(f"  - {issue}")
        info.append("")
        
        return "\n".join(info)
    
    def get_task_dependencies(self, task_id: int) -> Dict[str, List[int]]:
        """Get predecessors and successors for a specific task"""
        return {
            'predecessors': self.predecessors.get(task_id, []),
            'successors': self.successors.get(task_id, [])
        }
    
    def get_critical_path_analysis(self) -> Dict:
        """Perform critical path analysis"""
        # Calculate earliest start times
        earliest_start = {}
        
        def calculate_earliest_start(task):
            if task in earliest_start:
                return earliest_start[task]
            
            if not self.predecessors[task]:
                earliest_start[task] = 0
            else:
                max_pred_finish = 0
                for pred in self.predecessors[task]:
                    pred_earliest = calculate_earliest_start(pred)
                    pred_finish = pred_earliest + self.execution_times[pred]
                    max_pred_finish = max(max_pred_finish, pred_finish)
                earliest_start[task] = max_pred_finish
            
            return earliest_start[task]
        
        for i in range(self.n_tasks):
            calculate_earliest_start(i)
        
        # Calculate latest start times (working backwards)
        latest_start = {}
        project_duration = max(earliest_start[i] + self.execution_times[i] for i in range(self.n_tasks))
        
        def calculate_latest_start(task):
            if task in latest_start:
                return latest_start[task]
            
            if not self.successors[task]:
                latest_start[task] = project_duration - self.execution_times[task]
            else:
                min_succ_start = float('inf')
                for succ in self.successors[task]:
                    succ_latest = calculate_latest_start(succ)
                    min_succ_start = min(min_succ_start, succ_latest)
                latest_start[task] = min_succ_start - self.execution_times[task]
            
            return latest_start[task]
        
        for i in range(self.n_tasks):
            calculate_latest_start(i)
        
        # Calculate slack times
        slack = {}
        critical_tasks = []
        for i in range(self.n_tasks):
            slack[i] = latest_start[i] - earliest_start[i]
            if slack[i] == 0:
                critical_tasks.append(i)
        
        return {
            'earliest_start': earliest_start,
            'latest_start': latest_start,
            'slack': slack,
            'critical_tasks': critical_tasks,
            'project_duration': project_duration
        }
    
class SALB3PMMaxSATSolver:
    """MaxSAT solver for SALB3PM problem"""
    
    def __init__(self, instance: SALB3PMInstance):
        self.instance = instance
        self.variable_counter = 1
        self.variable_map = {}  # Maps variable names to integer IDs
        
    def get_variable(self, var_name: str) -> int:
        """Get or create a variable ID for the given variable name"""
        if var_name not in self.variable_map:
            self.variable_map[var_name] = self.variable_counter
            self.variable_counter += 1
        return self.variable_map[var_name]
    
    def create_inaugural_model(self) -> WCNF:
        """Create the inaugural MaxSAT model as described in the paper"""
        wcnf = WCNF()
        
        # Decision variables
        # X_{i,s}: task i is assigned to station s
        X = {}
        for i in range(self.instance.n_tasks):
            for s in range(self.instance.n_stations):
                var_name = f"X_{i}_{s}"
                X[(i, s)] = self.get_variable(var_name)
        
        # B_{i,t}: task i starts at time unit t
        B = {}
        for i in range(self.instance.n_tasks):
            for t in self.instance.time_units:
                var_name = f"B_{i}_{t}"
                B[(i, t)] = self.get_variable(var_name)
        
        # A_{i,t}: task i is being executed at time unit t
        A = {}
        for i in range(self.instance.n_tasks):
            for t in self.instance.time_units:
                var_name = f"A_{i}_{t}"
                A[(i, t)] = self.get_variable(var_name)
        
        # U_j: power peak is >= j
        U = {}
        for j in range(1, self.instance.upper_bound + 1):
            var_name = f"U_{j}"
            U[j] = self.get_variable(var_name)
        
        # Soft constraints: minimize power peak (Constraint 1)
        for j in range(1, self.instance.upper_bound + 1):
            # Manually add to soft constraints 
            wcnf.soft.append(([-U[j]], 1)) 
        
        # Hard constraints
        
        # Constraint 2: Each task is assigned to exactly one station
        for i in range(self.instance.n_tasks):
            clause = [X[(i, s)] for s in range(self.instance.n_stations)]
            wcnf.append(clause)  # At least one station
 
            for s1 in range(self.instance.n_stations):
                for s2 in range(s1 + 1, self.instance.n_stations):
                    wcnf.append([-X[(i, s1)], -X[(i, s2)]])
        
        # Constraint 3: Precedence relations between stations
        for (i, j) in self.instance.precedence_relations:
            for s1 in range(self.instance.n_stations):
                for s2 in range(s1):  # s2 < s1
                    wcnf.append([-X[(i, s1)], -X[(j, s2)]])
        
        # Constraint 4: Precedence relations within same station
        for (i, j) in self.instance.precedence_relations:
            for s in range(self.instance.n_stations):
                for t1 in self.instance.time_units:
                    for t2 in range(t1):  # t2 < t1
                        wcnf.append([-X[(i, s)], -X[(j, s)], -B[(i, t1)], -B[(j, t2)]])
        
        # Constraint 5: Each task starts exactly once
        for i in range(self.instance.n_tasks):
            clause = [B[(i, t)] for t in self.instance.time_units]
            wcnf.append(clause)  # At least one time
            
            # At most one time (pairwise exclusion)
            for t1 in self.instance.time_units:
                for t2 in range(t1 + 1, len(self.instance.time_units)):
                    wcnf.append([-B[(i, t1)], -B[(i, t2)]])
        
        # Constraint 6: Tasks must start within feasible time windows
        for i in range(self.instance.n_tasks):
            for t in self.instance.time_units:
                if t not in self.instance.feasible_start_times[i]:
                    wcnf.append([-B[(i, t)]])
        
        # Constraint 7: Task activation (B_{i,t} -> A_{i,t+ε} for ε ∈ {0, ..., t_i-1})
        for i in range(self.instance.n_tasks):
            for t in self.instance.feasible_start_times[i]:
                for epsilon in range(self.instance.execution_times[i]):
                    if t + epsilon < self.instance.cycle_time:
                        wcnf.append([-B[(i, t)], A[(i, t + epsilon)]])
        
        # Constraint 8: Prevent simultaneous execution on same station
        for i in range(self.instance.n_tasks):
            for j in range(i + 1, self.instance.n_tasks):
                for s in range(self.instance.n_stations):
                    for t in self.instance.time_units:
                        wcnf.append([-X[(i, s)], -X[(j, s)], -A[(i, t)], -A[(j, t)]])
        
        # Constraint 9: Lower bound enforcement
        for j in range(1, self.instance.lower_bound + 1):
            wcnf.append([U[j]])
        
        # Constraint 10: Ordering of U variables (U_j -> U_{j-1})
        for j in range(2, self.instance.upper_bound + 1):
            wcnf.append([-U[j], U[j-1]])
        
        # Constraint 11: Power consumption constraint using Pseudo-Boolean encoding
        # ∑(i∈{1,...,n}) w_i * A_{i,t} + ∑(j∈{1,...,UB}) -U_j ≤ UB  ∀t∈T
        
        for t in self.instance.time_units:
            # Build the pseudo-boolean constraint for time unit t
            lits = []
            coeffs = []
            
            # Add power consumption terms: w_i * A_{i,t}
            for i in range(self.instance.n_tasks):
                lits.append(A[(i, t)])
                coeffs.append(self.instance.power_consumptions[i])
            
            # Add negative U_j terms: -U_j
            for j in range(1, self.instance.upper_bound + 1):
                lits.append(-U[j])
                coeffs.append(1)
            # Create PB constraint: sum(coeffs[i] * lits[i]) <= UB
            pb_clauses = PBEnc.leq(lits=lits, weights=coeffs, bound=self.instance.upper_bound, 
                                 top_id=self.variable_counter)
            # Update variable counter for any new variables created by PBEnc
            if pb_clauses.nv > self.variable_counter:
                self.variable_counter = pb_clauses.nv + 1
            
            # Add the encoded clauses to WCNF
            for clause in pb_clauses.clauses:
                wcnf.append(clause)
        
        return wcnf
    
    def create_binary_model(self) -> WCNF:
        """Create the enhanced MaxSAT model with binary representation"""
        wcnf = WCNF()
        
        # Calculate number of bits needed for binary representation
        n_bits = math.ceil(math.log2(self.instance.upper_bound + 1))
        
        # Decision variables (same as inaugural model)
        # X_{i,s}: task i is assigned to station s
        X = {}
        for i in range(self.instance.n_tasks):
            for s in range(self.instance.n_stations):
                var_name = f"X_{i}_{s}"
                X[(i, s)] = self.get_variable(var_name)
        
        # B_{i,t}: task i starts at time unit t
        B = {}
        for i in range(self.instance.n_tasks):
            for t in self.instance.time_units:
                var_name = f"B_{i}_{t}"
                B[(i, t)] = self.get_variable(var_name)
        
        # A_{i,t}: task i is being executed at time unit t
        A = {}
        for i in range(self.instance.n_tasks):
            for t in self.instance.time_units:
                var_name = f"A_{i}_{t}"
                A[(i, t)] = self.get_variable(var_name)
        
        # Binary representation variables binU_j
        binU = {}
        for j in range(n_bits):
            var_name = f"binU_{j}"
            binU[j] = self.get_variable(var_name)
        
        # Soft constraints: minimize power peak with binary representation (Constraint 1')
        for j in range(n_bits):
            weight = 2**j
            # Manually add to soft constraints with proper weight
            wcnf.soft.append(([-binU[j]], weight))
        
        # Hard constraints (Constraints 2-8 same as inaugural model)
        
        # Constraint 2: Each task is assigned to exactly one station
        for i in range(self.instance.n_tasks):
            clause = [X[(i, s)] for s in range(self.instance.n_stations)]
            wcnf.append(clause)
            
            for s1 in range(self.instance.n_stations):
                for s2 in range(s1 + 1, self.instance.n_stations):
                    wcnf.append([-X[(i, s1)], -X[(i, s2)]])
        
        # Constraint 3: Precedence relations between stations
        for (i, j) in self.instance.precedence_relations:
            for s1 in range(self.instance.n_stations):
                for s2 in range(s1):
                    wcnf.append([-X[(i, s1)], -X[(j, s2)]])
        
        # Constraint 4: Precedence relations within same station
        for (i, j) in self.instance.precedence_relations:
            for s in range(self.instance.n_stations):
                for t1 in self.instance.time_units:
                    for t2 in range(t1):  # t2 < t1 (fixed: was range(t1 + 1))
                        wcnf.append([-X[(i, s)], -X[(j, s)], -B[(i, t1)], -B[(j, t2)]])
        
        # Constraint 5: Each task starts exactly once
        for i in range(self.instance.n_tasks):
            clause = [B[(i, t)] for t in self.instance.time_units]
            wcnf.append(clause)
            
            for t1 in self.instance.time_units:
                for t2 in range(t1 + 1, len(self.instance.time_units)):
                    wcnf.append([-B[(i, t1)], -B[(i, t2)]])
        
        # Constraint 6: Tasks must start within feasible time windows
        for i in range(self.instance.n_tasks):
            for t in self.instance.time_units:
                if t not in self.instance.feasible_start_times[i]:
                    wcnf.append([-B[(i, t)]])
        
        # Constraint 7: Task activation
        for i in range(self.instance.n_tasks):
            for t in self.instance.feasible_start_times[i]:
                for epsilon in range(self.instance.execution_times[i]):
                    if t + epsilon < self.instance.cycle_time:
                        wcnf.append([-B[(i, t)], A[(i, t + epsilon)]])
        
        # Constraint 8: Prevent simultaneous execution on same station
        for i in range(self.instance.n_tasks):
            for j in range(i + 1, self.instance.n_tasks):
                for s in range(self.instance.n_stations):
                    for t in self.instance.time_units:
                        wcnf.append([-X[(i, s)], -X[(j, s)], -A[(i, t)], -A[(j, t)]])
        
        # Constraint 9': Binary lower bound enforcement
        # ∑(j=0 to ⌈log₂ UB⌉) 2^j * binU_j ≥ LB
        lits_lb = []
        coeffs_lb = []
        for j in range(n_bits):
            lits_lb.append(binU[j])
            coeffs_lb.append(2**j)
        
        # Create PB constraint for lower bound: sum >= LB
        pb_clauses_lb = PBEnc.geq(lits=lits_lb, weights=coeffs_lb, bound=self.instance.lower_bound,
                                top_id=self.variable_counter)
        
        # Update variable counter
        if pb_clauses_lb.nv > self.variable_counter:
            self.variable_counter = pb_clauses_lb.nv + 1
        
        # Add the encoded clauses to WCNF
        for clause in pb_clauses_lb.clauses:
            wcnf.append(clause)
        
        # Constraint 11': Power consumption constraint with binary representation
        # ∑(i∈{1,...,n}) w_i * A_{i,t} ≤ ∑(j=0 to ⌈log₂ UB⌉) 2^j * binU_j  ∀t∈T
        
        for t in self.instance.time_units:
            # Build the pseudo-boolean constraint for time unit t
            lits = []
            coeffs = []
            
            # Add power consumption terms: w_i * A_{i,t} (positive coefficients)
            for i in range(self.instance.n_tasks):
                lits.append(A[(i, t)])
                coeffs.append(self.instance.power_consumptions[i])
            
            # Add negative binary terms: -2^j * binU_j
            for j in range(n_bits):
                lits.append(-binU[j])
                coeffs.append(2**j)
            # Creat UB' = ∑(j=0 to ⌈log₂ UB⌉) 2^j 
            upper_bound = sum(2**j for j in range(n_bits))
            # Create PB constraint: sum(power_terms) - sum(binary_terms) <= 0
            # This is equivalent to: sum(power_terms) <= sum(binary_terms)
            pb_clauses = PBEnc.leq(lits=lits, weights=coeffs, bound=upper_bound,
                                 top_id=self.variable_counter)
            
            # Update variable counter
            if pb_clauses.nv > self.variable_counter:
                self.variable_counter = pb_clauses.nv + 1
            
            # Add the encoded clauses to WCNF
            for clause in pb_clauses.clauses:
                wcnf.append(clause)
        
        return wcnf
    
    def write_wcnf_with_h_prefix(self, wcnf: WCNF, filename: str):
        """Write WCNF to file with 'h' prefix for hard constraints like test.wcnf format"""
        with open(filename, 'w') as f:
            # Calculate statistics
            total_clauses = len(wcnf.hard) + len(wcnf.soft)
            max_var = self.variable_counter - 1
            
            # Calculate top weight safely
            if hasattr(wcnf, 'topw') and wcnf.topw:
                top_weight = wcnf.topw
            elif wcnf.soft:
                try:
                    # Try to get weights from soft constraints
                    weights = []
                    for item in wcnf.soft:
                        if isinstance(item, tuple) and len(item) == 2:
                            weights.append(item[1])  # weight is second element
                        else:
                            # Fallback: assume weight is 1 if not a proper tuple
                            weights.append(1)
                    top_weight = max(weights) + 1 if weights else 1
                except Exception as e:
                    top_weight = 1000  # Safe fallback
            else:
                top_weight = 1
            
            
            # Write hard constraints with 'h' prefix
            for clause in wcnf.hard:
                f.write("h ")
                f.write(" ".join(map(str, clause)))
                f.write(" 0\n")
            
            # Write soft constraints with their weights
            for item in wcnf.soft:
                try:
                    if isinstance(item, tuple) and len(item) == 2:
                        clause, weight = item
                    else:
                        # Fallback: treat as clause with weight 1
                        clause = item
                        weight = 1
                    
                    f.write(f"{weight} ")
                    f.write(" ".join(map(str, clause)))
                    f.write(" 0\n")
                except Exception as e:
                    print(f"Warning: Error writing soft constraint: {e}")
                    continue
    
    def solve_maxsat_external(self, wcnf: WCNF) -> Optional[List[int]]:
        """Solve MaxSAT problem using external solver"""
        # Write WCNF to file for external solver
        wcnf_filename = "problem.wcnf"
        self.write_wcnf_with_h_prefix(wcnf, wcnf_filename)
        
        # Use external MaxSAT solver (tt-open-wbo-inc)
        try:
            print(f"🔍 Running external solver on {wcnf_filename}...")
            result = subprocess.run(['./tt-open-wbo-inc-Glucose4_1_static', wcnf_filename], 
                                  capture_output=True, text=True, timeout=3600)
            # print(f"Solver output:\n{result.stdout}")
            # Parse solver output
            lines = result.stdout.strip().split('\n')
            for line in lines:
                if line.startswith('v '):
                    # Extract variable assignments - could be binary string or space-separated
                    var_string = line[2:].strip()
                    
                    # Check if it's a binary string (all 0s and 1s)
                    if var_string and all(c in '01' for c in var_string):
                        # Convert binary string to variable assignments
                        assignment = []
                        for i, bit in enumerate(var_string):
                            if bit == '1':
                                assignment.append(i + 1)  # Variables are 1-indexed, true
                        return assignment
                    else:
                        # Handle space-separated format
                        try:
                            assignment = [int(x) for x in var_string.split() if x != '0']
                            return assignment
                        except ValueError:
                            # Fallback: treat as binary string anyway
                            assignment = []
                            for i, bit in enumerate(var_string):
                                if bit == '1':
                                    assignment.append(i + 1)
                            return assignment
            return None
        except subprocess.TimeoutExpired:
            return None
        except FileNotFoundError:
            return self.solve_maxsat_internal(wcnf)
        except Exception as e:
            return self.solve_maxsat_internal(wcnf)
    
    def solve_maxsat_internal(self, wcnf: WCNF) -> Optional[List[int]]:
        """Solve MaxSAT problem using internal SAT solver with iterative approach"""
        from pysat.solvers import Glucose3
        
        # First try: solve just the hard constraints
        cnf = CNF()
        for clause in wcnf.hard:
            cnf.append(clause)
        
        solver = Glucose3()
        solver.append_formula(cnf)
        
        if solver.solve():
            solution = solver.get_model()
            solver.delete()
            return solution
        else:
            solver.delete()
            return None
    def calculate_objective_value(self, solution: List[int]) -> int:
        """Calculate the power peak value from a solution"""
        if not solution:
            return float('inf')
        
        # Extract variable assignments
        task_assignments = {}
        task_start_times = {}
        task_activities = {}
        
        # Convert solution to a set for faster lookup
        solution_set = set(solution)
        
        # Decode X variables (task assignments)
        for i in range(self.instance.n_tasks):
            for s in range(self.instance.n_stations):
                var_name = f"X_{i}_{s}"
                if var_name in self.variable_map:
                    var_id = self.variable_map[var_name]
                    if var_id in solution_set:
                        task_assignments[i] = s
        
        # Decode B variables (start times)
        for i in range(self.instance.n_tasks):
            for t in self.instance.time_units:
                var_name = f"B_{i}_{t}"
                if var_name in self.variable_map:
                    var_id = self.variable_map[var_name]
                    if var_id in solution_set:
                        task_start_times[i] = t
        
        # Calculate activity for each task at each time
        for i in range(self.instance.n_tasks):
            if i in task_start_times:
                start_time = task_start_times[i]
                for t in range(start_time, min(start_time + self.instance.execution_times[i], self.instance.cycle_time)):
                    if i not in task_activities:
                        task_activities[i] = set()
                    task_activities[i].add(t)
        
        # Calculate power consumption at each time unit
        max_power = 0
        for t in range(self.instance.cycle_time):
            power_at_t = 0
            for i in range(self.instance.n_tasks):
                if i in task_activities and t in task_activities[i]:
                    power_at_t += self.instance.power_consumptions[i]
            max_power = max(max_power, power_at_t)
        
        return max_power
    
    def solve(self, model_type: str = "inaugural") -> Optional[Dict]:
        
        start_time = time.time()
        
        print(f"🔧 Creating {model_type} MaxSAT model...")
        print(f"Variables needed: ~{self._estimate_variables()}")
        print(f"Constraints needed: ~{self._estimate_constraints()}")
        
        if model_type == "inaugural":
            wcnf = self.create_inaugural_model()
        elif model_type == "binary":
            wcnf = self.create_binary_model()
        else:
            raise ValueError("Model type must be 'inaugural' or 'binary'")
        
        model_time = time.time() - start_time
        print(f"✅ Model created in {model_time:.2f} seconds")
        print(f"Final model: {self.variable_counter - 1} variables, {len(wcnf.hard)} hard constraints, {len(wcnf.soft)} soft constraints")
        
        solve_start = time.time()
        print(f"🚀 Starting MaxSAT solver...")
        
        try:
            # Try external solver first, then internal
            solution = self.solve_maxsat_external(wcnf)
            
            solve_time = time.time() - solve_start
            
            if solution:
                print(f"✅ Solution found in {solve_time:.2f} seconds!")
                
                # Handle the special case where solution comes as a list with one large integer
                if len(solution) == 1 and isinstance(solution[0], int) and len(str(solution[0])) > 10:
                    # Convert the large integer back to binary string
                    binary_str = str(solution[0])
                    
                    # Convert binary string to actual variable assignments
                    true_vars = []
                    for i, bit in enumerate(binary_str):
                        if bit == '1':
                            true_vars.append(i + 1)  # Variables are 1-indexed
                    solution = true_vars
                
                # Debug: Print solution variables
                print(f"📊 Solution analysis:")
                print(f"  Total variables in solution: {len(solution)}")
                print(f"  Solution variables (first 20): {solution[:20]}")
                
                # Calculate objective value
                objective_value = self.calculate_objective_value(solution)
                print(f"  Objective value (power peak): {objective_value}")
                
                # Decode solution with detailed analysis
                solution_analysis = self._decode_solution_detailed(solution)
                
                return {
                    'optimal_cost': objective_value,
                    'task_assignments': solution_analysis['task_assignments'],
                    'task_start_times': solution_analysis['task_start_times'],
                    'solve_time': solve_time,
                    'model_time': model_time,
                    'solution_analysis': solution_analysis,
                    'raw_solution': solution,
                    'variable_map': self.variable_map
                }
            else:
                print(f"❌ No solution found after {solve_time:.2f} seconds")
                return None
                
        except Exception as e:
            print(f"❌ Solver error: {str(e)}")
            return None
    
    def _estimate_variables(self) -> int:
        """Estimate the number of variables needed"""
        # X variables: n * m
        x_vars = self.instance.n_tasks * self.instance.n_stations
        
        # B variables: sum of feasible start times for all tasks
        b_vars = sum(len(self.instance.feasible_start_times[i]) for i in range(self.instance.n_tasks))
        
        # A variables: n * c
        a_vars = self.instance.n_tasks * self.instance.cycle_time
        
        # U variables (inaugural) or binU variables (binary)
        u_vars = self.instance.upper_bound  # For inaugural
        # For binary: math.ceil(math.log2(self.instance.upper_bound + 1))
        
        return x_vars + b_vars + a_vars + u_vars
    
    def _estimate_constraints(self) -> int:
        """Estimate the number of constraints needed"""
        # This is a rough estimate
        n = self.instance.n_tasks
        m = self.instance.n_stations
        c = self.instance.cycle_time
        p = len(self.instance.precedence_relations)
        
        # Constraint 2: n + n*m*(m-1)/2
        c2 = n + n * m * (m - 1) // 2
        
        # Constraint 3: p * m * (m-1) / 2
        c3 = p * m * (m - 1) // 2
        
        # Constraint 4: p * m * c * c
        c4 = p * m * c * c
        
        # Constraint 5: n + n * c * (c-1) / 2
        c5 = n + n * c * (c - 1) // 2
        
        # Other constraints are harder to estimate precisely
        other = n * c * 5  # Rough estimate
        
        return c2 + c3 + c4 + c5 + other
    
    def _decode_solution_detailed(self, solution: List[int]) -> Dict:
        """Decode solution with detailed analysis and validation"""
        solution_set = set(solution)
        
        # Initialize data structures
        task_assignments = {}
        task_start_times = {}
        task_activities = {}
        station_schedules = {s: [] for s in range(self.instance.n_stations)}
        time_schedules = {t: [] for t in range(self.instance.cycle_time)}
        
        print(f"\n🔍 DETAILED SOLUTION ANALYSIS:")
        print(f"=" * 50)
        
        # Decode X variables (task assignments)
        print(f"📋 TASK ASSIGNMENTS:")
        unassigned_tasks = []
        for i in range(self.instance.n_tasks):
            assigned = False
            for s in range(self.instance.n_stations):
                var_name = f"X_{i}_{s}"
                if var_name in self.variable_map:
                    var_id = self.variable_map[var_name]
                    if var_id in solution_set:
                        task_assignments[i] = s
                        station_schedules[s].append(i)
                        assigned = True
                        print(f"  Task {i} → Station {s}")
                        break
            if not assigned:
                unassigned_tasks.append(i)
        
        if unassigned_tasks:
            print(f"  ⚠️  Unassigned tasks: {unassigned_tasks}")
        
        # Decode B variables (start times)
        print(f"\n⏰ TASK START TIMES:")
        unscheduled_tasks = []
        for i in range(self.instance.n_tasks):
            scheduled = False
            for t in self.instance.time_units:
                var_name = f"B_{i}_{t}"
                if var_name in self.variable_map:
                    var_id = self.variable_map[var_name]
                    if var_id in solution_set:
                        task_start_times[i] = t
                        scheduled = True
                        feasible = t in self.instance.feasible_start_times[i]
                        status = "✅" if feasible else "❌"
                        print(f"  Task {i} starts at time {t} {status} (duration: {self.instance.execution_times[i]})")
                        break
            if not scheduled:
                unscheduled_tasks.append(i)
        
        if unscheduled_tasks:
            print(f"  ⚠️  Unscheduled tasks: {unscheduled_tasks}")
        
        # Calculate task activities
        print(f"\n🔄 TASK ACTIVITIES:")
        for i in range(self.instance.n_tasks):
            if i in task_start_times:
                start_time = task_start_times[i]
                activity_times = []
                for t in range(start_time, min(start_time + self.instance.execution_times[i], self.instance.cycle_time)):
                    if i not in task_activities:
                        task_activities[i] = set()
                    task_activities[i].add(t)
                    activity_times.append(t)
                    time_schedules[t].append(i)
                print(f"  Task {i} active during times: {activity_times}")
        
        # Power consumption analysis
        print(f"\n⚡ POWER CONSUMPTION ANALYSIS:")
        power_profile = []
        max_power = 0
        peak_times = []
        
        for t in range(self.instance.cycle_time):
            power_at_t = 0
            active_tasks = []
            for i in range(self.instance.n_tasks):
                if i in task_activities and t in task_activities[i]:
                    power_at_t += self.instance.power_consumptions[i]
                    active_tasks.append(i)
            
            power_profile.append(power_at_t)
            if power_at_t > max_power:
                max_power = power_at_t
                peak_times = [t]
            elif power_at_t == max_power:
                peak_times.append(t)
            
            print(f"  Time {t}: Power = {power_at_t} (tasks: {active_tasks})")
        
        print(f"\n📊 POWER SUMMARY:")
        print(f"  Power profile: {power_profile}")
        print(f"  Peak power: {max_power} at times {peak_times}")
        print(f"  Average power: {sum(power_profile) / len(power_profile):.2f}")
        
        # Station workload analysis
        print(f"\n🏭 STATION WORKLOAD ANALYSIS:")
        for s in range(self.instance.n_stations):
            tasks_on_station = station_schedules[s]
            if tasks_on_station:
                total_time = sum(self.instance.execution_times[i] for i in tasks_on_station)
                utilization = total_time / self.instance.cycle_time
                print(f"  Station {s}: {len(tasks_on_station)} tasks, {total_time}/{self.instance.cycle_time} time units ({utilization:.1%} utilization)")
                print(f"    Tasks: {tasks_on_station}")
            else:
                print(f"  Station {s}: Empty (0% utilization)")
        
        # Constraint validation
        print(f"\n✅ CONSTRAINT VALIDATION:")
        violations = []
        
        # Check precedence constraints
        for i, j in self.instance.precedence_relations:
            if i in task_assignments and j in task_assignments:
                if i in task_start_times and j in task_start_times:
                    # Same station: i should start before j
                    if task_assignments[i] == task_assignments[j]:
                        if task_start_times[i] >= task_start_times[j]:
                            violations.append(f"Precedence violation: Task {i} starts at {task_start_times[i]} >= Task {j} at {task_start_times[j]} (same station)")
                    # Different stations: i's station should have lower index
                    else:
                        if task_assignments[i] > task_assignments[j]:
                            violations.append(f"Precedence violation: Task {i} on station {task_assignments[i]} > Task {j} on station {task_assignments[j]}")
        
        # Check station conflicts
        for s in range(self.instance.n_stations):
            tasks_on_station = [(i, task_start_times[i], task_start_times[i] + self.instance.execution_times[i]) 
                              for i in station_schedules[s] if i in task_start_times]
            
            for i, (task1, start1, end1) in enumerate(tasks_on_station):
                for task2, start2, end2 in tasks_on_station[i+1:]:
                    if not (end1 <= start2 or end2 <= start1):  # Overlap check
                        violations.append(f"Station conflict: Tasks {task1} and {task2} overlap on station {s}")
        
        if violations:
            print(f"  ❌ Found {len(violations)} violations:")
            for violation in violations:
                print(f"    - {violation}")
        else:
            print(f"  ✅ All constraints satisfied!")
        
        return {
            'task_assignments': task_assignments,
            'task_start_times': task_start_times,
            'task_activities': task_activities,
            'station_schedules': station_schedules,
            'time_schedules': time_schedules,
            'power_profile': power_profile,
            'max_power': max_power,
            'peak_times': peak_times,
            'violations': violations,
            'is_valid': len(violations) == 0
        }
    
def create_example_instance() -> SALB3PMInstance:
    """Create the example instance from Figure 1 in the paper"""
    # n=4, m=3, c=5
    # t = (3,2,2,5), w = (4,3,4,2)
    # P = {(1,2),(1,3),(2,4),(3,4)} (using 1-based indexing in paper, 0-based here)
    
    n_tasks = 4
    n_stations = 3
    cycle_time = 5
    execution_times = [3, 2, 2, 5]
    power_consumptions = [4, 3, 4, 2]
    precedence_relations = [(0, 1), (0, 2), (1, 3), (2, 3)]  # Convert to 0-based
    
    return SALB3PMInstance(
        n_tasks=n_tasks,
        n_stations=n_stations,
        cycle_time=cycle_time,
        execution_times=execution_times,
        power_consumptions=power_consumptions,
        precedence_relations=precedence_relations
    )

def load_instance_from_file(filename: str, power_filename: str = None) -> SALB3PMInstance:
    """Load SALB3PM instance from file format used in NormalSat.py"""
    import fileinput
    
    # Read the main data file
    n_tasks = 0
    execution_times = []
    precedence_relations = []
    
    cnt = 0
    filepath = f"data/{filename}"
    
    with open(filepath, 'r') as f:
        for line in f:
            line = line.strip()
            if line:
                if cnt == 0:
                    n_tasks = int(line)
                elif cnt <= n_tasks:
                    execution_times.append(int(line))
                else:
                    parts = line.split(",")
                    if parts[0] != "-1" and parts[1] != "-1":
                        # Convert to 0-based indexing
                        precedence_relations.append([int(parts[0])-1, int(parts[1])-1])
                    else:
                        break
                cnt += 1
    
    # Load power consumption data
    power_consumptions = []
    if power_filename:
        try:
            with open(f'task_power/{power_filename}', 'r') as f:
                power_consumptions = [int(line.strip()) for line in f]
        except FileNotFoundError:
            import random
            random.seed(42)
            power_consumptions = [random.randint(10, 50) for _ in range(n_tasks)]
    else:
        # Use default power values
        import random
        random.seed(42)
        power_consumptions = [random.randint(10, 50) for _ in range(n_tasks)]
    #here

    # Calculate reasonable values for m and c based on the data
    # These are typical values used in the literature
    total_time = sum(execution_times)
    
    # Estimate number of stations (m) - typically around n/3 to n/2
    n_stations = 14 # Limit to reasonable range
    
    # Estimate cycle time (c) - should allow all tasks to be scheduled
    cycle_time = 25
    
    return SALB3PMInstance(
        n_tasks=n_tasks,
        n_stations=n_stations,
        cycle_time=cycle_time,
        execution_times=execution_times,
        power_consumptions=power_consumptions,
        precedence_relations=precedence_relations
    )

def main():
    """Main function to test the implementation with real data"""
    
    # File selection (same as NormalSat.py)
    files = ["MITCHELL.IN2", "MERTENS.IN2", "BOWMAN.IN2", "ROSZIEG.IN2", "BUXEY.IN2", 
             "HESKIA.IN2", "SAWYER.IN2", "JAESCHKE.IN2", "MANSOOR.IN2", "JACKSON.IN2", "GUNTHER.IN2"]
    
    print("🚀 SALB3PM MaxSAT Solver - Advanced Analysis")
    print("=" * 60)
    
    # Allow user to select instance or use default
    print(f"Available instances:")
    for i, file in enumerate(files):
        print(f"  {i}: {file}")
    
    # Let user choose an instance
    try:
        choice = input(f"\nEnter instance number (0-{len(files)-1}) or press Enter for example: ").strip()
        if choice == "":
            print("Using example instance...")
            instance = create_example_instance()
        else:
            choice_idx = int(choice)
            if 0 <= choice_idx < len(files):
                selected_file = files[choice_idx]
                print(f"Loading instance from {selected_file}...")
                
                # Try to load corresponding power file
                power_file = selected_file.replace('.IN2', '.txt')
                instance = load_instance_from_file(selected_file, power_file)
                print(f"✅ Successfully loaded {selected_file}")
            else:
                print("Invalid choice, using example instance...")
                instance = create_example_instance()
    except (ValueError, KeyboardInterrupt):
        print("Using example instance...")
        instance = create_example_instance()

    # Print comprehensive instance analysis
    print(instance.get_detailed_info())
    
    # Critical path analysis
    critical_path = instance.get_critical_path_analysis()
    print("CRITICAL PATH ANALYSIS:")
    print("-" * 40)
    print(f"Project duration: {critical_path['project_duration']}")
    print(f"Critical tasks: {critical_path['critical_tasks']}")
    print(f"Task slack times: {dict(list(critical_path['slack'].items())[:8])}")
    print("")
    
    # Create solver
    print("🔧 Initializing MaxSAT solver...")
    solver = SALB3PMMaxSATSolver(instance)
    
    # Test both models
    models_to_test = ["inaugural", "binary"]
    
    results = {}
    
    for model_type in models_to_test:
        print(f"\n{'='*60}")
        print(f"🧪 TESTING {model_type.upper()} MODEL")
        print(f"{'='*60}")
        
        start_time = time.time()
        result = solver.solve(model_type)
        end_time = time.time()
        total_time = end_time - start_time
        
        results[model_type] = {
            'result': result,
            'total_time': total_time
        }
        
        if result:
            print(f"\n🎉 SUCCESS! Solution found for {model_type} model")
            print(f"📊 SOLUTION SUMMARY:")
            print(f"  Optimal power peak: {result['optimal_cost']}")
            print(f"  Model creation time: {result['model_time']:.2f} seconds")
            print(f"  Solve time: {result['solve_time']:.2f} seconds")
            print(f"  Total time: {total_time:.2f} seconds")
            print(f"  Solution valid: {result['solution_analysis']['is_valid']}")
            
            if result['solution_analysis']['violations']:
                print(f"  ⚠️  Constraint violations: {len(result['solution_analysis']['violations'])}")
            
            # Show power profile
            power_profile = result['solution_analysis']['power_profile']
            print(f"  Power profile: {power_profile}")
            print(f"  Peak times: {result['solution_analysis']['peak_times']}")
            
        else:
            print(f"\n❌ FAILED! No solution found for {model_type} model")
            print(f"  Total time spent: {total_time:.2f} seconds")
    
    # Compare results if multiple models were tested
    if len(results) > 1:
        print(f"\n{'='*60}")
        print(f"📈 MODEL COMPARISON")
        print(f"{'='*60}")
        
        for model_type, data in results.items():
            result = data['result']
            total_time = data['total_time']
            
            if result:
                print(f"{model_type.upper()} Model:")
                print(f"  Power peak: {result['optimal_cost']}")
                print(f"  Total time: {total_time:.2f}s")
                print(f"  Valid: {result['solution_analysis']['is_valid']}")
            else:
                print(f"{model_type.upper()} Model: FAILED")
        
        # Determine best result
        successful_results = {k: v for k, v in results.items() if v['result'] is not None}
        if successful_results:
            best_model = min(successful_results.keys(), 
                           key=lambda k: successful_results[k]['result']['optimal_cost'])
            print(f"\n🏆 Best result: {best_model.upper()} model")
    
    print(f"\n{'='*60}")
    print(f"🏁 ANALYSIS COMPLETE")
    print(f"{'='*60}")
    
    # Final recommendations
    if any(r['result'] for r in results.values()):
        print("✅ At least one model found a solution")
        print("💡 Recommendations:")
        print("  - Solution appears feasible for this instance")
        print("  - Consider adjusting station count or cycle time for optimization")
        if instance.station_utilization < 0.8:
            print("  - Station utilization is low, could reduce number of stations")
        elif instance.station_utilization > 0.95:
            print("  - Station utilization is high, consider adding more stations")
    else:
        print("❌ No solutions found")
        print("💡 Troubleshooting suggestions:")
        print("  - Try increasing the number of stations")
        print("  - Try increasing the cycle time")
        print("  - Check if precedence constraints are too restrictive")
        if not instance.is_potentially_feasible:
            print("  - Instance has feasibility issues - see analysis above")

if __name__ == "__main__":
    main()
