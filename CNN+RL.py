import numpy as np
import torch
import torch.nn as nn
import random
from collections import deque
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.animation import FuncAnimation
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(device)
class Gridd:
    def __init__(self):
        self.grid_size=10
        self.agent=[0,0]
        self.boss=[0,0]
    def render(self):
        grid=np.zeros((40,40,3),dtype=np.uint8)
        grid[self.agent[0]*4:self.agent[0]*4+4,self.agent[1]*4:self.agent[1]*4+4]=[0,255,0]
        grid[self.boss[0]*4:self.boss[0]*4+4,self.boss[1]*4:self.boss[1]*4+4]=[255,0,0]
        return grid
    def reset(self):
        self.agent = [np.random.randint(0, self.grid_size), np.random.randint(0, self.grid_size)]
        self.boss= [np.random.randint(0, self.grid_size), np.random.randint(0, self.grid_size)]
        while self.agent==self.boss:
             self.agent = [np.random.randint(0, self.grid_size), np.random.randint(0, self.grid_size)]
        return self.render()
    def step(self,action):
        if action==0:#up
            self.agent[0]=max(0,self.agent[0]-1)
        if action==1:#down
            self.agent[0]=min(9,self.agent[0]+1)
        if action==2: #right
            self.agent[1]=min(9,self.agent[1]+1)
        if action==3:#left
            self.agent[1]=max(0,self.agent[1]-1)
        if self.agent==self.boss:
            reword=1
            done=True
        else:
            reword=-0.01
            done=False
        return self.render(),reword,done
class CNN(nn.Module) :
    def __init__(self):
        super().__init__()
        self.conv1=nn.Conv2d(3,32,3)
        self.conv2=nn.Conv2d(32,64,3)
        self.flat=nn.Flatten()
        self.pool=nn.MaxPool2d(2,2)
        self.fc1=nn.Linear(4096,124)
        self.fc2=nn.Linear(124,64)
        self.fc3=nn.Linear(64,4)
    def forward(self,x):
        x=self.pool(torch.relu(self.conv1(x)))
        x=self.pool(torch.relu(self.conv2(x)))
        x=self.flat(x)
        x=torch.relu(self.fc1(x))
        x=torch.relu(self.fc2(x))
        x=self.fc3(x)
        return x
class buffero:
    def __init__(self,capicty):
        self.buffer=deque(maxlen=capicty)
    def add(self,action,reword,done,state,next_state):
        return self.buffer.append((action,reword,done,state,next_state))
    def randoom(self,batch_size):
        return random.sample(self.buffer ,batch_size)
    def __len__(self):
        return len(self.buffer)
buffer_cap=10000
target_update=10
policy_net = CNN().to(device)
target_net = CNN().to(device)
target_net.load_state_dict(policy_net.state_dict())
gamma=0.99
epislon=1
epislon_decay=0.999
epislon_min=0.05
loss=nn.MSELoss()
losss = None
wins = 0
solved = False
steps_history = []
optimize=torch.optim.Adam(policy_net.parameters(),lr=0.001 )
buffer=buffero(buffer_cap)
m=input("enter 1 for train enter 2 for loed")
if m=="1":
    for episode in range(10000):
        done=False
        steps=0
        game=Gridd()
        current_stat=game.reset()
        while not done:
            steps+=1
            if steps >= 300:
                break
            if epislon > np.random.rand():
                action=np.random.randint(0,4)
            else:
                with torch.no_grad():
                    state_tensor = torch.FloatTensor(current_stat).permute(2,0,1).unsqueeze(0).to(device) / 255.0
                    action = torch.argmax(policy_net(state_tensor)).item()
            next_state,reword,done=game.step(action)
            buffer.add(action,reword,done,current_stat,next_state)
            current_stat = next_state
            if len(buffer)>=64:
                exp=buffer.randoom(64)
                actions,rewords,dones,current_stats,next_states=zip(*exp)
                actions_b = torch.LongTensor(actions).to(device)
                rewords_b=torch.FloatTensor(rewords).to(device)
                dones_b=torch.FloatTensor(dones).to(device)
                current_stats_b = torch.FloatTensor(np.array(current_stats)).permute(0,3,1,2).to(device) / 255.0
                next_states_b = torch.FloatTensor(np.array(next_states)).permute(0,3,1,2).to(device) / 255.0
                target = rewords_b + gamma * target_net(next_states_b).max(1)[0].detach() * (1 - dones_b)
                prediction = policy_net(current_stats_b).gather(1, actions_b.unsqueeze(1)).squeeze(1)
                optimize.zero_grad()
                losss=loss(prediction,target)
                losss.backward()
                optimize.step()
                torch.cuda.empty_cache()
        epislon=max(epislon*epislon_decay,epislon_min)
        steps_history.append(steps)
        if done:
            wins += 1
        if episode % 100 == 0 and episode > 0:
            avg = np.mean(steps_history[-100:])
            win_rate = wins / 100
            print(f"ep {episode} | avg steps {avg:.1f} | win rate {win_rate:.0%} | eps {epislon:.3f}")
            wins = 0
        if len(steps_history) >= 100:
            recent_wins=0
            for s in steps_history[-100]:
                if s<300:
                    recent_wins+=1
                if np.mean(steps_history[-100:]) < 25 and recent_wins / 100 > 0.4 and epislon <0.2:
                    print(f"SOLVED at episode {episode}")
                    solved=True
                    break 
        if solved==True:
            break          
        if episode %10==0:
            print(f"episode {episode} || loss {losss} || steps {steps}")
            torch.save(policy_net.state_dict(), 'grid_cnn_dqn.pth')
            print(f"brain saved suc")

        if episode % target_update == 0:
            target_net.load_state_dict(policy_net.state_dict())
if m=="2":
    policy_net.load_state_dict(torch.load('grid_cnn_dqn.pth', map_location=torch.device('cpu')))
    policy_net.eval()
    policy_net.to(torch.device('cpu'))

    all_episodes = []

    for ep in range(10):
        game = Gridd()
        state = game.reset()
        done = False
        steps = 0
        frames = [(game.agent.copy(), game.boss.copy())]
        while not done:
            steps += 1
            if steps >= 300:
                break
            with torch.no_grad():
                state_tensor = torch.FloatTensor(state).permute(2,0,1).unsqueeze(0) / 255.0
                action = torch.argmax(policy_net(state_tensor)).item()
            state, _, done = game.step(action)
            frames.append((game.agent.copy(), game.boss.copy()))
        result = "WIN" if done else "LOSE"
        print(f"ep {ep+1} | steps {steps} | {result}")
        all_episodes.append((frames, result, steps))
    all_frames = []
    episode_labels = []
    for ep_idx, (frames, result, ep_steps) in enumerate(all_episodes):
        if ep_steps >= 300:  # skip failed episodes
            print(f"Episode {ep_idx+1} FAILED - skipping visualization")
            continue
        for i, f in enumerate(frames):
            all_frames.append(f)
            episode_labels.append(f"Episode {ep_idx+1} | Step {i} | {result}")

    fig, ax = plt.subplots(figsize=(5,5))

    def update(i):
        ax.clear()
        ax.set_xlim(0, 10)
        ax.set_ylim(0, 10)
        ax.set_xticks(range(10))
        ax.set_yticks(range(10))
        ax.grid(True)
        agent, boss = all_frames[i]
        ax.add_patch(patches.Rectangle((agent[1], 9-agent[0]), 1, 1, color='green'))
        ax.add_patch(patches.Rectangle((boss[1], 9-boss[0]), 1, 1, color='red'))
        ax.set_title(episode_labels[i])

    ani = FuncAnimation(fig, update, frames=len(all_frames), interval=300)
    plt.show()