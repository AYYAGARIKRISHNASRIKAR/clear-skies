class FertilizerRecommendationEngine:
    def __init__(self):
        self.soil_requirements = {
            'Clay': {'N': 120, 'P': 60, 'K': 100},
            'Sandy': {'N': 150, 'P': 80, 'K': 140},
            'Loam': {'N': 100, 'P': 50, 'K': 90},
            'Silt': {'N': 110, 'P': 55, 'K': 95},
            'Peaty': {'N': 80, 'P': 40, 'K': 70},
            'Chalky': {'N': 130, 'P': 70, 'K': 110},
        }
        self.crop_requirements = {
            'Rice': {'N': 1.2, 'P': 0.8, 'K': 1.0},
            'Wheat': {'N': 1.1, 'P': 0.9, 'K': 0.8},
            'Maize': {'N': 1.3, 'P': 1.0, 'K': 1.1},
            'Cotton': {'N': 1.0, 'P': 0.7, 'K': 1.3},
            'Sugarcane': {'N': 1.5, 'P': 1.2, 'K': 1.4},
        }
        self.fertilizer_prices = {'Urea': 0.45, 'DAP': 0.75, 'MOP': 0.55}

    def analyze_soil_deficiency(self, current_npk, soil_type, crop_type='Rice', area_hectares=1.0):
        base_req = self.soil_requirements.get(soil_type, self.soil_requirements['Loam'])
        crop_mult = self.crop_requirements.get(crop_type, self.crop_requirements['Rice'])
        optimal_npk = {
            'N': base_req['N'] * crop_mult['N'],
            'P': base_req['P'] * crop_mult['P'],
            'K': base_req['K'] * crop_mult['K'],
        }
        deficiencies = {
            'N': max(0, optimal_npk['N'] - current_npk.get('N', 0)),
            'P': max(0, optimal_npk['P'] - current_npk.get('P', 0)),
            'K': max(0, optimal_npk['K'] - current_npk.get('K', 0)),
        }
        recs = []
        total_cost = 0.0
        if deficiencies['N'] > 10:
            urea_per_hectare = deficiencies['N'] * 2.17
            total_urea = urea_per_hectare * area_hectares
            cost = total_urea * self.fertilizer_prices['Urea']
            recs.append({
                'fertilizer':'Urea (46% N)','quantity_kg_per_hectare':round(urea_per_hectare,1),
                'total_quantity_kg':round(total_urea,1),'nutrient':'Nitrogen',
                'deficiency_kg_per_hectare':round(deficiencies['N'],1),'total_cost_usd':round(cost,2),
                'application_timing':'Split application recommended'
            })
            total_cost += cost
        if deficiencies['P'] > 5:
            dap_per_hectare = deficiencies['P'] * 2.17
            total_dap = dap_per_hectare * area_hectares
            cost = total_dap * self.fertilizer_prices['DAP']
            recs.append({
                'fertilizer':'DAP (18-46-0)','quantity_kg_per_hectare':round(dap_per_hectare,1),
                'total_quantity_kg':round(total_dap,1),'nutrient':'Phosphorus',
                'deficiency_kg_per_hectare':round(deficiencies['P'],1),'total_cost_usd':round(cost,2),
                'application_timing':'Apply at planting time'
            })
            total_cost += cost
        if deficiencies['K'] > 8:
            mop_per_hectare = deficiencies['K'] * 1.67
            total_mop = mop_per_hectare * area_hectares
            cost = total_mop * self.fertilizer_prices['MOP']
            recs.append({
                'fertilizer':'MOP (0-0-60)','quantity_kg_per_hectare':round(mop_per_hectare,1),
                'total_quantity_kg':round(total_mop,1),'nutrient':'Potassium',
                'deficiency_kg_per_hectare':round(deficiencies['K'],1),'total_cost_usd':round(cost,2),
                'application_timing':'Split application recommended'
            })
            total_cost += cost
        return {
            'soil_type': soil_type, 'crop_type': crop_type, 'area_hectares': area_hectares,
            'current_npk_kg_per_hectare': current_npk, 'optimal_npk_kg_per_hectare': optimal_npk,
            'deficiencies_kg_per_hectare': deficiencies, 'severity_level': self._severity(deficiencies),
            'recommendations': recs, 'total_cost_usd': round(total_cost, 2),
            'cost_per_hectare_usd': round(total_cost/area_hectares, 2) if area_hectares>0 else 0,
            'environmental_impact': self._impact(recs)
        }

    def _severity(self, d):
        m = max(d.values()) if d else 0
        if m > 50: return 'Severe'
        if m > 25: return 'Moderate'
        if m > 10: return 'Mild'
        return 'Minimal'

    def _impact(self, recs):
        total_load = sum(r.get('total_quantity_kg',0) for r in recs)
        if total_load > 500: return {'impact_level':'High','mitigation':'Consider organic alternatives'}
        if total_load > 200: return {'impact_level':'Medium','mitigation':'Apply in splits to reduce runoff'}
        return {'impact_level':'Low','mitigation':'Follow recommended rates'}
