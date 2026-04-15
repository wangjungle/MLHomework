## README

这是机器学习的课程作业

#### 作业内容

+ 实验三：K-means 算法解决多分类问题

+ 实验四：PCA 算法消除噪声

+ 实验五：EM 算法解决混合高斯模型聚类问题

+ 实验七：基于 CNN 的手写数字识别

#### 代码运行

本项目使用uv进行包管理，所以需要安装uv环境，对于不使用uv进行包管理的用户，请自行安装依赖库，作业的核心文件是`kmeans.py,em.py,pca.py,cnn_mnist.py`

对于使用uv的用户
```bash
git clone https://github.com/wangjungle/MLHomework.git
cd ./MLHomework
uv sync
uv run <file name>
```