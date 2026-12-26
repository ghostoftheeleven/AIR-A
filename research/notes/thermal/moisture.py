"""Counterfactual scale test. No RH-to-sorption law. Prescribes a *measured* change of water mass."""
from thermal import Model,Case,save
def change(dm_mg):
    model=Model(Case())
    y=(0.,)*5
    # Use free-water vaporization latent heat only as a scale. Positive sorption warms the sheet.
    q_sorption=dm_mg*2.4535/300.
    def f(temp):
        flow=list(model.flux(temp,0.))
        flow[3]+=q_sorption
        return flow
    out=[]
    for k in range(1500):
        mid=model.add(y,f(y),.1)
        y=model.add(y,f(mid),.2)
        if k+1 not in {150,300,600,1500}:continue
        mg_he,mg_air=model.tilt(y,0.)
        actual=dm_mg*(k+1)/1500
        out.append(dict(stipulated_water_gain_mg=dm_mg,t_s=(k+1)*.2,water_gained_mg=actual,
           heat_at_skin_W=q_sorption,gas_drift_mg=mg_he,cavity_limit_mg=mg_air,
           net_He_minus_water_mg=mg_he-actual,net_both_minus_water_mg=mg_he+mg_air-actual))
    return out
if __name__=='__main__':
    save('moisture',(r for m in [10.,53.83051015,-53.83051015] for r in change(m)))
