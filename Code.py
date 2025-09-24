import pandas as pd
import numpy as np
import random
import matplotlib.pyplot as plt

class ProblemData:
    def __init__(self, file_path):
        self.file_path = "/content/drive/MyDrive/GP/rc101_full_data.xlsx"
        self.customers_df = None
        self.distance_matrix = None
        self.energy_matrix = None
        self.time_matrix = None
        self.noise_matrix = None
        self._load_data()

    def _load_data(self):
        xls = pd.ExcelFile(self.file_path)
        self.customers_df = pd.read_excel(xls, sheet_name="Customers")
        self.distance_matrix = self._df_to_matrix(pd.read_excel(xls, sheet_name="Distance_Matrix"))
        self.energy_matrix = self._df_to_matrix(pd.read_excel(xls, sheet_name="Energy_Matrix"))
        self.time_matrix = self._df_to_matrix(pd.read_excel(xls, sheet_name="Time_Matrix"))
        self.noise_matrix = self._df_to_matrix(pd.read_excel(xls, sheet_name="Noise_Matrix"))

    def _df_to_matrix(self, df):
        # Assuming the first column is 'Unnamed: 0' and contains node names
        # and the rest of the columns are numerical data for the matrix
        return df.set_index(df.columns[0]).values

class Customer:
    def __init__(self, id, x, y, demand, ready_time, due_time, service_time, is_charging_station=False, charging_speed=0):
        self.id = id
        self.x = x
        self.y = y
        self.demand = demand
        self.ready_time = ready_time
        self.due_time = due_time
        self.service_time = service_time
        self.is_charging_station = is_charging_station
        self.charging_speed = charging_speed

class Vehicle:
    def __init__(self, id, capacity, battery_capacity, energy_consumption_rate, fixed_cost, driver_wage_per_hour):
        self.id = id
        self.capacity = capacity
        self.battery_capacity = battery_capacity
        self.energy_consumption_rate = energy_consumption_rate
        self.fixed_cost = fixed_cost
        self.driver_wage_per_hour = driver_wage_per_hour

class Chromosome:
    def __init__(self, routes=None):
        # Each route is a list of node IDs (customer or charging station)
        # e.g., [[0, 1, 5, 0], [0, 2, 3, 4, 0]] where 0 is the depot
        self.routes = routes if routes is not None else []
        self.fitness = {
            'Z1': float('inf'),  # Economic cost
            'Z2': float('inf'),  # Environmental emissions
            'Z3': float('inf')   # Social impact/noise cost
        }
        self.is_feasible = False
        self.total_energy_used = 0
        self.total_delay = 0
        self.num_recharges = 0

    def __repr__(self):
        return f"Chromosome(routes={self.routes}, Z1={self.fitness['Z1']:.2f}, Z2={self.fitness['Z2']:.2f}, Z3={self.fitness['Z3']:.2f}, Feasible={self.is_feasible})"

    def __lt__(self, other):
        # For sorting chromosomes based on fitness (e.g., Z1 for simplicity in initial sorting)
        # A more complex comparison would involve multi-objective optimization
        return self.fitness['Z1'] < other.fitness['Z1']

class GeneticAlgorithm:
    def __init__(self, data_file, num_vehicles, vehicle_capacity, vehicle_battery_capacity, energy_consumption_rate, fixed_cost, driver_wage_per_hour, population_size, num_generations, num_customers_to_use=None):
        self.data = ProblemData(data_file)
        self.customers = self._parse_customers(num_customers_to_use)
        self.depot = self.customers[0] # Depot is customer with ID 0
        self.charging_stations = [c for c in self.customers if c.is_charging_station and c.id != 0]
        self.vehicles = [Vehicle(i, vehicle_capacity, vehicle_battery_capacity, energy_consumption_rate, fixed_cost, driver_wage_per_hour) for i in range(num_vehicles)]
        self.population_size = population_size
        self.num_generations = num_generations
        self.population = []
        self.customer_map = {c.id: c for c in self.customers}

    def _parse_customers(self, num_customers_to_use=None):
        customers = []
        # Always include the depot (Customer_ID 0)
        depot_row = self.data.customers_df[self.data.customers_df["Customer_ID"] == 0].iloc[0]
        customers.append(Customer(
            id=int(depot_row["Customer_ID"]),
            x=depot_row["X"],
            y=depot_row["Y"],
            demand=depot_row["Demand"],
            ready_time=depot_row["ReadyTime"], 
            due_time=depot_row["DueDate"],     
            service_time=depot_row["ServiceTime"],
            is_charging_station=depot_row["Charging_Station"] == 1,
            charging_speed=depot_row["Charging_Speed"]
        ))

        # Add other customers, respecting num_customers_to_use
        other_customers_df = self.data.customers_df[self.data.customers_df["Customer_ID"] != 0]
        if num_customers_to_use:
            # Take a sample of non-depot customers
            # Ensure we don't try to sample more than available
            num_to_sample = min(num_customers_to_use - 1, len(other_customers_df)) # -1 for depot
            sampled_customers_df = other_customers_df.sample(n=num_to_sample, random_state=42) # For reproducibility
        else:
            sampled_customers_df = other_customers_df

        for index, row in sampled_customers_df.iterrows():
            is_charging_station = row["Charging_Station"] == 1
            charging_speed = row["Charging_Speed"] if is_charging_station else 0
            customers.append(Customer(
                id=int(row["Customer_ID"]),
                x=row["X"],
                y=row["Y"],
                demand=row["Demand"] if not is_charging_station else 0, # CS have no demand
                ready_time=row["ReadyTime"] if not is_charging_station else 0, # CS have no time window for service
                due_time=row["DueDate"] if not is_charging_station else float("inf"), # CS have no time window for service
                service_time=row["ServiceTime"] if not is_charging_station else 0, # CS have no service time
                is_charging_station=is_charging_station,
                charging_speed=charging_speed
            ))
        return customers

    def _generate_initial_population(self):
        # Generate initial population with more diverse and potentially feasible routes
        customer_ids = [c.id for c in self.customers if c.id != 0 and not c.is_charging_station] # Exclude depot and charging stations

        for _ in range(self.population_size):
            # Use the improved _split_customers_into_routes for initial population
            random.shuffle(customer_ids) # Randomize customer order for each chromosome
            routes = self._split_customers_into_routes(customer_ids)
            self.population.append(Chromosome(routes))

    def _evaluate_fitness(self, chromosome):
        total_economic_cost = 0
        total_environmental_emissions = 0
        total_social_impact = 0
        total_energy_used = 0
        total_delay = 0
        num_recharges = 0
        is_feasible = True

        # Penalties
        capacity_violation_penalty = 10000 
        time_window_violation_penalty = 10000 
        battery_violation_penalty = 10000 
        unvisited_customer_penalty = 100000 
        invalid_route_structure_penalty = 100000

        visited_customers_in_chromosome = set()

        for vehicle_idx, route in enumerate(chromosome.routes):
            vehicle = self.vehicles[vehicle_idx % len(self.vehicles)] # Cycle through available vehicles
            current_load = 0
            current_energy = vehicle.battery_capacity # Start with full battery
            current_time = 0 # Start time at depot

            # Add fixed cost for using the vehicle
            total_economic_cost += vehicle.fixed_cost

            # Ensure route starts and ends at depot
            if not route or route[0] != self.depot.id or route[-1] != self.depot.id:
                is_feasible = False
                total_economic_cost += invalid_route_structure_penalty # Heavy penalty for invalid route structure
                continue

            for i in range(len(route) - 1):
                from_node_id = route[i]
                to_node_id = route[i+1]

                from_customer = self.customer_map[from_node_id]
                to_customer = self.customer_map[to_node_id]

                # Get travel metrics
                travel_distance = self.data.distance_matrix[from_node_id, to_node_id]
                travel_energy = self.data.energy_matrix[from_node_id, to_node_id]
                travel_time = self.data.time_matrix[from_node_id, to_node_id]
                noise_factor = self.data.noise_matrix[from_node_id, to_node_id]

                # Update current time and check time windows
                current_time += travel_time

                # Check time window for the 'to_customer'
                if current_time < to_customer.ready_time:
                    wait_time = to_customer.ready_time - current_time
                    current_time = to_customer.ready_time
                elif current_time > to_customer.due_time:
                    total_economic_cost += time_window_violation_penalty
                    is_feasible = False
                    total_delay += (current_time - to_customer.due_time)

                current_time += to_customer.service_time

                # Update energy and check battery constraints
                current_energy -= travel_energy
                total_energy_used += travel_energy

                if current_energy < 0:
                    is_feasible = False
                    total_economic_cost += battery_violation_penalty

                # Handle charging stations
                if to_customer.is_charging_station and to_node_id != self.depot.id:
                    # Simulate charging to full capacity
                    energy_needed = vehicle.battery_capacity - current_energy
                    # Avoid division by zero if charging_speed is 0
                    if to_customer.charging_speed > 0:
                        charging_time = energy_needed / to_customer.charging_speed
                        current_energy = vehicle.battery_capacity
                        current_time += charging_time
                        num_recharges += 1
                    else:
                        # If charging speed is 0, it's not a functional charging station
                        is_feasible = False
                        total_economic_cost += battery_violation_penalty # Penalize if vehicle needs charge but CS is not functional

                # Update load and check capacity constraints
                if not to_customer.is_charging_station and to_node_id != self.depot.id:
                    current_load += to_customer.demand
                    if current_load > vehicle.capacity:
                        is_feasible = False
                        total_economic_cost += capacity_violation_penalty

                # Mark customer as visited (only if it's a customer, not depot or CS)
                if to_node_id != self.depot.id and not to_customer.is_charging_station:
                    visited_customers_in_chromosome.add(to_node_id)

                # Calculate costs
                # Z1: Economic cost (fixed cost + driver wage + energy + penalties)
                total_economic_cost += (travel_time / 60) * vehicle.driver_wage_per_hour # Assuming driver wage is per hour
                # Energy cost is part of Z1
                # Penalties are added above

                # Z2: Environmental emissions (energy * emission_factor * CO2_price)
                # Assuming a fixed emission factor and CO2 price for now
                emission_factor = 0.5 
                co2_price = 0.1 
                total_environmental_emissions += travel_energy * emission_factor * co2_price

                # Z3: Social impact/noise cost (arc usage * noise factor)
                total_social_impact += travel_distance * noise_factor # Using distance as proxy for arc usage

            # After each route, ensure vehicle returns to depot and has enough energy
            # This is implicitly handled by the loop if the last node is depot
            # But we need to check final energy level if it's not a charging station before returning to depot
            if route[-1] == self.depot.id:
                # Check energy to return to depot from last customer
                pass

        # Check if all non-depot, non-charging station customers are visited exactly once
        all_customers_to_visit = {c.id for c in self.customers if c.id != 0 and not c.is_charging_station}
        if visited_customers_in_chromosome != all_customers_to_visit:
            is_feasible = False
            total_economic_cost += unvisited_customer_penalty * (len(all_customers_to_visit) - len(visited_customers_in_chromosome))

        chromosome.fitness['Z1'] = total_economic_cost
        chromosome.fitness['Z2'] = total_environmental_emissions
        chromosome.fitness['Z3'] = total_social_impact
        chromosome.is_feasible = is_feasible
        chromosome.total_energy_used = total_energy_used
        chromosome.total_delay = total_delay
        chromosome.num_recharges = num_recharges

    def _selection(self, k=3):
        selected_population = []
        # Remove the filtering condition to allow more diversity in selection
        # tournament = [ind for ind in tournament if len([n for r in ind.routes for n in r if n != self.depot.id]) >= 4]
        while len(selected_population) < self.population_size:
            tournament = random.sample(self.population, k)
            winner = min(tournament, key=lambda chrom: chrom.fitness['Z1'])
            selected_population.append(winner)
        return selected_population

    def _crossover(self, parent1, parent2):
        p1_customers = [node for route in parent1.routes for node in route if node != self.depot.id and not self.customer_map[node].is_charging_station]
        p2_customers = [node for route in parent2.routes for node in route if node != self.depot.id and not self.customer_map[node].is_charging_station]

        # Ensure both parents have the same set of customers for OX1 to work correctly
        # If not, return copies of parents to avoid errors, but this indicates a problem in population generation/representation
        if set(p1_customers) != set(p2_customers) or not p1_customers or not p2_customers:
            # print("!!! Customer sets differ or empty, returning parents as offspring.")
            return Chromosome(routes=[r[:] for r in parent1.routes]), Chromosome(routes=[r[:] for r in parent2.routes])

        size = len(p1_customers)
        if size < 2: # Not enough customers to perform meaningful crossover
            return Chromosome(routes=[r[:] for r in parent1.routes]), Chromosome(routes=[r[:] for r in parent2.routes])

        cut1, cut2 = sorted(random.sample(range(size), 2))

        # OX1 for offspring1
        offspring1_customers = [None] * size
        offspring1_customers[cut1:cut2] = p1_customers[cut1:cut2]
        
        # Fill remaining positions using parent2's order
        p2_fill_sequence = [x for x in p2_customers if x not in offspring1_customers[cut1:cut2]]
        
        current_p2_idx = 0
        for i in range(size):
            if offspring1_customers[i] is None:
                offspring1_customers[i] = p2_fill_sequence[current_p2_idx]
                current_p2_idx += 1

        # OX1 for offspring2
        offspring2_customers = [None] * size
        offspring2_customers[cut1:cut2] = p2_customers[cut1:cut2]
        
        # Fill remaining positions using parent1's order
        p1_fill_sequence = [x for x in p1_customers if x not in offspring2_customers[cut1:cut2]]

        current_p1_idx = 0
        for i in range(size):
            if offspring2_customers[i] is None:
                offspring2_customers[i] = p1_fill_sequence[current_p1_idx]
                current_p1_idx += 1

        # Split customers into routes using the improved _split_customers_into_routes
        routes1 = self._split_customers_into_routes(offspring1_customers)
        routes2 = self._split_customers_into_routes(offspring2_customers)

        return Chromosome(routes=routes1), Chromosome(routes=routes2)

    def _mutation(self, chromosome, mutation_rate=0.15): # Increased mutation rate
        mutated_chromosome = Chromosome(routes=[route[:] for route in chromosome.routes])  # Deep copy

        if random.random() < mutation_rate:
            # Flatten all customers (excluding depot and charging stations)
            all_customers = [node_id for route in mutated_chromosome.routes for node_id in route if node_id != self.depot.id and not self.customer_map[node_id].is_charging_station]
            
            if len(all_customers) >= 2:
                # Perform swap mutation on two random customer positions globally
                idx1, idx2 = random.sample(range(len(all_customers)), 2)
                all_customers[idx1], all_customers[idx2] = all_customers[idx2], all_customers[idx1]

                # Rebuild routes using split function
                mutated_chromosome.routes = self._split_customers_into_routes(all_customers)
            
            # Additional mutation: try to insert/remove/swap charging stations
            if random.random() < 0.5: # Probability for CS mutation
                # Flatten all nodes (customers and CS, excluding depot)
                all_nodes = [node_id for route in mutated_chromosome.routes for node_id in route if node_id != self.depot.id]
                if len(all_nodes) > 0:
                    # Option 1: Insert a random CS if not present and feasible
                    if random.random() < 0.5 and self.charging_stations:
                        cs_to_insert = random.choice(self.charging_stations).id
                        if cs_to_insert not in all_nodes:
                            insert_pos = random.randrange(len(all_nodes) + 1)
                            all_nodes.insert(insert_pos, cs_to_insert)
                            mutated_chromosome.routes = self._split_customers_into_routes(all_nodes)
                    
                    # Option 2: Remove a random CS if present
                    elif random.random() < 0.5:
                        cs_nodes = [node for node in all_nodes if self.customer_map[node].is_charging_station]
                        if cs_nodes:
                            node_to_remove = random.choice(cs_nodes)
                            all_nodes.remove(node_to_remove)
                            mutated_chromosome.routes = self._split_customers_into_routes(all_nodes)

        return mutated_chromosome

    def _split_customers_into_routes(self, customer_sequence):
        routes = []
        unassigned_customers = list(customer_sequence)
        # No random.shuffle here, as customer_sequence comes from GA operators

        # Keep track of customers already assigned to a route in this split operation
        assigned_in_split = set()

        # Iterate through vehicles to create routes
        for vehicle_idx in range(len(self.vehicles)):
            vehicle = self.vehicles[vehicle_idx]
            current_route = [self.depot.id] # Start at depot
            current_load = 0
            current_energy = vehicle.battery_capacity
            current_time = 0 # Start time at depot
            route_recharges = 0

            # Try to add customers to the current route
            customers_to_consider = [c_id for c_id in unassigned_customers if c_id not in assigned_in_split]
            
            # Introduce probabilistic selection for the next customer
            while customers_to_consider:
                # Calculate probabilities based on distance (closer customers have higher probability)
                # Invert distance so closer customers have higher 'score'
                scores = []
                for c_id in customers_to_consider:
                    dist = self.data.distance_matrix[current_route[-1], c_id]
                    # Add a small epsilon to avoid division by zero for dist=0
                    score = 1.0 / (dist + 0.001) 
                    scores.append(score)
                
                total_score = sum(scores)
                probabilities = [s / total_score for s in scores]

                # Select next customer based on probabilities
                next_customer_id = random.choices(customers_to_consider, weights=probabilities, k=1)[0]
                customers_to_consider.remove(next_customer_id) # Remove from consideration for this route

                next_customer = self.customer_map[next_customer_id]

                # --- Check feasibility to add next_customer directly ---
                from_node_id = current_route[-1]
                dist_to_next = self.data.distance_matrix[from_node_id, next_customer_id]
                energy_to_next = self.data.energy_matrix[from_node_id, next_customer_id]
                time_to_next = self.data.time_matrix[from_node_id, next_customer_id]

                temp_load = current_load + next_customer.demand
                temp_energy = current_energy - energy_to_next
                arrival_time_at_next = current_time + time_to_next

                can_add_directly = True
                if temp_load > vehicle.capacity: can_add_directly = False
                if temp_energy < 0: can_add_directly = False
                if arrival_time_at_next > next_customer.due_time: can_add_directly = False

                if can_add_directly: # Add customer directly
                    current_route.append(next_customer_id)
                    assigned_in_split.add(next_customer_id)
                    current_load = temp_load
                    current_energy = temp_energy
                    current_time = max(arrival_time_at_next, next_customer.ready_time) + next_customer.service_time
                else: # Cannot add directly, try to insert a charging station or skip
                    best_cs_insert = None
                    min_detour_with_cs = float('inf')

                    for cs in self.charging_stations:
                        if cs.charging_speed <= 0: continue

                        # Path: current_node -> CS -> customer
                        dist_curr_to_cs = self.data.distance_matrix[from_node_id, cs.id]
                        energy_curr_to_cs = self.data.energy_matrix[from_node_id, cs.id]
                        time_curr_to_cs = self.data.time_matrix[from_node_id, cs.id]

                        if current_energy - energy_curr_to_cs < 0: continue # Cannot reach CS

                        # Simulate charge at CS
                        energy_after_charge = vehicle.battery_capacity
                        time_at_cs_arrival = current_time + time_curr_to_cs
                        charging_time = (vehicle.battery_capacity - (current_energy - energy_curr_to_cs)) / cs.charging_speed
                        time_after_charge = time_at_cs_arrival + charging_time

                        # Path: CS -> customer
                        dist_cs_to_customer = self.data.distance_matrix[cs.id, next_customer_id]
                        energy_cs_to_customer = self.data.energy_matrix[cs.id, next_customer_id]
                        time_cs_to_customer = self.data.time_matrix[cs.id, next_customer_id]

                        if energy_after_charge - energy_cs_to_customer < 0: continue # Cannot reach customer from CS

                        final_arrival_time_at_customer = time_after_charge + time_cs_to_customer
                        if final_arrival_time_at_customer > next_customer.due_time: continue # Time window violation

                        # Check if adding CS and then customer is feasible with load
                        if current_load + next_customer.demand > vehicle.capacity: continue

                        detour = dist_curr_to_cs + dist_cs_to_customer - dist_to_next
                        if detour < min_detour_with_cs:
                            min_detour_with_cs = detour
                            best_cs_insert = cs
                    
                    if best_cs_insert: # Insert CS and then customer
                        current_route.append(best_cs_insert.id)
                        route_recharges += 1
                        current_energy = vehicle.battery_capacity # Fully charged
                        current_time = time_after_charge # Time after charging at CS

                        current_route.append(next_customer_id)
                        assigned_in_split.add(next_customer_id)
                        current_load += next_customer.demand
                        current_energy -= energy_cs_to_customer
                        current_time = max(final_arrival_time_at_customer, next_customer.ready_time) + next_customer.service_time
                    else:
                        # Cannot add this customer to current route, break from inner loop and try next vehicle
                        break # Break from while loop for customers_to_consider
            
            # If route is not just [depot, depot], add it
            if len(current_route) > 1: # Check if any customers were added
                current_route.append(self.depot.id) # End current route at depot
                routes.append(current_route)

        # Handle any remaining unassigned customers by creating new routes for them
        # This is a fallback to ensure all customers are attempted to be visited
        remaining_unassigned_final = [c_id for c_id in customer_sequence if c_id not in assigned_in_split]
        if remaining_unassigned_final:
            # print(f"Warning: {len(remaining_unassigned_final)} customers could not be assigned in _split_customers_into_routes. Creating new routes.")
            for c_id in remaining_unassigned_final:
                routes.append([self.depot.id, c_id, self.depot.id]) # Simple route for unassigned

        return routes

    def _survivor_selection(self, population, offspring, elitism_count):
        combined_population = population + offspring
        # Sort by Z1 (economic cost) for now. In multi-objective, this would be more complex.
        combined_population.sort(key=lambda chrom: chrom.fitness['Z1'])
        return combined_population[:self.population_size]

    def _plot_routes(self, chromosome, filename="best_routes.png"):
        plt.figure(figsize=(10, 8))

        # Plot customers
        for customer in self.customers:
            if customer.id == self.depot.id:
                plt.plot(customer.x, customer.y, 's', color='red', markersize=10, label='Depot')
                plt.text(customer.x, customer.y, f' Depot', fontsize=9)
            elif customer.is_charging_station:
                plt.plot(customer.x, customer.y, '^', color='green', markersize=8, label='Charging Station')
                plt.text(customer.x, customer.y, f' CS {customer.id}', fontsize=9)
            else:
                plt.plot(customer.x, customer.y, 'o', color='blue', markersize=6, label='Customer')
                plt.text(customer.x, customer.y, f' {customer.id}', fontsize=9)

        # Plot routes
        colors = plt.cm.get_cmap('tab10', len(chromosome.routes))
        for i, route in enumerate(chromosome.routes):
            route_x = [self.customer_map[node_id].x for node_id in route]
            route_y = [self.customer_map[node_id].y for node_id in route]
            plt.plot(route_x, route_y, color=colors(i), linewidth=1.5, marker='.', markersize=5, label=f'Vehicle {i+1} Route')
            # Add arrows to indicate direction
            for j in range(len(route_x) - 1):
                plt.arrow(route_x[j], route_y[j], route_x[j+1] - route_x[j], route_y[j+1] - route_y[j],
                          head_width=0.5, head_length=0.5, fc=colors(i), ec=colors(i), length_includes_head=True)

        plt.title('Best Vehicle Routes')
        plt.xlabel('X Coordinate')
        plt.ylabel('Y Coordinate')
        plt.grid(True)
        # Create a single legend entry for 'Depot', 'Charging Station', 'Customer'
        handles, labels = plt.gca().get_legend_handles_labels()
        by_label = dict(zip(labels, handles))
        plt.legend(by_label.values(), by_label.keys(), loc='best')
        plt.savefig(filename)
        plt.close()
        print(f"Route visualization saved to {filename}")

    def run(self):
        self._generate_initial_population()
        print(f"Initial population generated with {len(self.population)} chromosomes.")
        # Evaluate initial population
        for chromosome in self.population:
            self._evaluate_fitness(chromosome)

        # Sort population by Z1 for initial inspection
        self.population.sort(key=lambda x: x.fitness['Z1'])

        # Store the best chromosome found across generations
        best_overall_chromosome = self.population[0]

        # GA loop
        for generation in range(self.num_generations):
            print(f"\nGeneration {generation + 1}/{self.num_generations}")

            # 1. Selection
            parents = self._selection()

            # 2. Crossover
            offspring = []
            for i in range(0, len(parents), 2):
                if i + 1 < len(parents):
                    parent1 = parents[i]
                    parent2 = parents[i+1]
                    child1, child2 = self._crossover(parent1, parent2)
                    offspring.append(child1)
                    offspring.append(child2)
                else:
                    offspring.append(parents[i]) # If odd number of parents, just add the last one

            # 3. Mutation
            mutated_offspring = []
            for child in offspring:
                mutated_offspring.append(self._mutation(child))

            # Evaluate offspring
            for child in mutated_offspring:
                self._evaluate_fitness(child)

            # 4. Survivor Selection
            elitism_count = 2 
            self.population = self._survivor_selection(self.population, mutated_offspring, elitism_count)

            # Update best overall chromosome
            if self.population[0].fitness['Z1'] < best_overall_chromosome.fitness['Z1']:
                best_overall_chromosome = self.population[0]

            print(f"Best chromosome in generation {generation + 1}: {self.population[0]}")
            top_3 = sorted(self.population, key=lambda c: c.fitness['Z1'])[:3]
            print("Top 3 in Generation", generation + 1, "=>", [round(c.fitness['Z1'], 2) for c in top_3])


        # Plot the best route found
        if best_overall_chromosome:
            self._plot_routes(best_overall_chromosome)

        # Return the best chromosome found
        return best_overall_chromosome
        


# Example usage
if __name__ == '__main__':
    # Define GA parameters
    DATA_FILE = 'rc101_full_data.xlsx'
    NUM_VEHICLES = 3  
    VEHICLE_CAPACITY = 200 
    VEHICLE_BATTERY_CAPACITY = 100 
    ENERGY_CONSUMPTION_RATE = 0.3 
    FIXED_COST = 100 
    DRIVER_WAGE_PER_HOUR = 25 
    POPULATION_SIZE = 50
    NUM_GENERATIONS = 30
    NUM_CUSTOMERS_TO_USE = 20 

    ga = GeneticAlgorithm(
        data_file=DATA_FILE,
        num_vehicles=NUM_VEHICLES,
        vehicle_capacity=VEHICLE_CAPACITY,
        vehicle_battery_capacity=VEHICLE_BATTERY_CAPACITY,
        energy_consumption_rate=ENERGY_CONSUMPTION_RATE,
        fixed_cost=FIXED_COST,
        driver_wage_per_hour=DRIVER_WAGE_PER_HOUR,
        population_size=POPULATION_SIZE,
        num_generations=NUM_GENERATIONS,
        num_customers_to_use=NUM_CUSTOMERS_TO_USE
    )
    best_chromosome = ga.run()
    if best_chromosome:
        print(f"\nFinal best chromosome found: {best_chromosome}")
        print(f"Total Energy Used: {best_chromosome.total_energy_used:.2f}")
        print(f"Total Delay: {best_chromosome.total_delay:.2f}")
        print(f"Number of Recharges: {best_chromosome.num_recharges}")





