import numpy as np
import matplotlib.pyplot as plt

x_train = np.loadtxt("data/x.dat")#(69,2)
y_train = np.loadtxt("data/y.dat")
y_train = y_train.reshape(-1, 1)#(69,1)

m, n=x_train.shape
x_ba=(np.sum(x_train,axis=1)/m).reshape(-1, 1)

theta = np.zeros((n, 1))

def h(x, theta):#(69,1)
    return(1/(1+np.exp(-1*np.dot(x,theta))))

def w(x, x_train, tau):#(69,1)
    return((np.exp(-np.sum((x-x_train)**2,axis=1)/(2*tau**2))).reshape(-1, 1))

def z(w, y, h):#(69,1)
    return(w*(y-h))

def grad(x, z, theta, lam=0.0001):#(2,1)
    return(np.dot(x.T,z)-lam*theta)
    
def D(w, h):#(69,69)
   return(np.diagflat(w*(h*(1-h))))

def H(x, D, m, lam=0.0001):#(2,2)
    return(-np.dot(np.dot(x.T,D),x)-lam*np.eye(n))

def lwlr_1(w, x_train, y_train, theta, lam=0.0001, alpha=1):
    h_val=h(x_train, theta)
    z_val=z(w, y_train, h_val)
    grad_val=grad(x_train, z_val, theta, lam)
    D_val=D(w, h_val)
    H_val=H(x_train, D_val, m, lam)
    l=1e-9*((-0.5*lam)*np.dot(theta.T,theta)+np.sum(w*(y_train*np.log(h_val)+(1-y_train)*np.log(1-h_val))))
    theta=theta - alpha*np.linalg.solve(H_val, grad_val)
    
    return theta, l
def lwlr(x_train, y_train, x, tau, theta=np.zeros((n, 1))):
    w_val=w(x, x_train, tau)

    max_iter = 50
    tol = 1e-6

    for i in range(max_iter):
        theta_new, loss = lwlr_1(w_val, x_train, y_train, theta, lam=0.0001)
        if np.linalg.norm(theta_new - theta) < tol:
            break
        theta = theta_new
    y_pre=h(x, theta)
    return (y_pre >= 0.5).astype(int)




def plot_lwlr(X, y, tau, res):
    """
    绘制局部加权逻辑回归(LWLR)决策边界

    X: 训练数据 (m,2)
    y: 训练标签 或 (m,1)
    tau: LWLR 带宽参数
    res: 网格分辨率
    lwlr: 调用 LWLR 的函数，返回 0/1 分类
    """
    pred = np.zeros((res, res))

    # 遍历网格每个点，计算 LWLR 预测
    for i in range(res):
        for j in range(res):
            x_query = np.array([[2*(i)/(res-1) - 1, 2*(j)/(res-1) - 1]])  # shape (1,2)
            pred[j, i] = lwlr(X, y, x_query, tau).item()

    # 绘制预测结果
    plt.figure(figsize=(6,6))
    plt.imshow(pred, extent=[0, res, 0, res], origin='lower',
               cmap='coolwarm', vmin=-0.4, vmax=1.3)

    # 绘制训练样本
    y = y.flatten()
    plt.scatter((res/2)*(1+X[y==0,0])+0.5, (res/2)*(1+X[y==0,1])+0.5, c='k', marker='o', label='y=0')
    plt.scatter((res/2)*(1+X[y==1,0])+0.5, (res/2)*(1+X[y==1,1])+0.5, c='k', marker='x', label='y=1')

    plt.axis('equal')
    plt.axis('off')
    plt.text(res/2 - res/7, res + res/20, f'tau = {tau}', fontsize=12)
    plt.show()

# 使用示例（放在你的程序最后）

plot_lwlr(x_train, y_train, tau=0.1, res=50)
