import time, numpy as np, gymnasium as gym, sys
from sbx import SAC
class Noise(gym.ObservationWrapper):
    def __init__(s, e, nf):
        super().__init__(e); d=e.observation_space.shape[0]; s.k=int(round(d/(1-nf)))-d
        s.rng=np.random.default_rng(0)
        s.observation_space=gym.spaces.Box(-np.inf,np.inf,(d+s.k,),np.float32)
    def observation(s,o): return np.concatenate([o,s.rng.standard_normal(s.k)]).astype(np.float32)
e=Noise(gym.make('HalfCheetah-v4'),0.98); print('obs',e.observation_space.shape,flush=True)
m=SAC('MlpPolicy',e,learning_starts=1000,batch_size=100,learning_rate=1e-3,policy_kwargs=dict(net_arch=[256,256]),seed=0,verbose=0)
m.learn(1500); t=time.time(); m.learn(2000,reset_num_timesteps=False); dt=time.time()-t
print('dec/s %.1f'%(2000/dt), '1M h %.2f'%(1e6/(2000/dt)/3600), flush=True)
