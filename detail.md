# 模型细节与训练过程

### 一

采用类似Spotify实验室的basic-pitch模型的架构，使用极小参数的轻量卷积神经网络对频谱图进行扫描。本模型在原模型的基础上，能够捕捉更多的音符，能够更好地表现细节，同时通过一些方法使得虽然细节变多，但是声音不会变嘈杂。

原论文：
<a href="https://ieeexplore.ieee.org/document/9746549" target="_blank">Bittner, R. M., Bosch, J. J., Rubinstein, D., Meseguer-Brocal, G., & Ewert, S. (2022). A Lightweight Instrument-Agnostic Model for Polyphonic Note Transcription and Multipitch Estimation. ICASSP 2022 - 2022 IEEE International Conference on Acoustics, Speech and Signal Processing (ICASSP), 781-785. </a>

### 二

##### 1、预处理

使用librosa将输入音频采样到22050HZ,计算 HCQT 谐波常数Q变换, 8个谐波, 216个频点

##### 2、训练部分
和原网络差不多，参数量略微增加(17k-25k)

模型输入：HCQT，形状 (batch, H=8, T=时间帧, F_contour=216)

 - 前两层卷积

是模型共享的特征提取部分，输入是 HCQT（谐波常数Q变换）

第一层Conv2d(8, 16, kernel_size=(5,5), padding=(2,2))，
后接BatchNorm2d(16) + ReLU，在每个局部窗口提取简单模式

第二层Conv2d(16, 8, kernel_size=(3,39), padding=(1,19))，
后接BatchNorm2d(8) + ReLU，时间上使用较小的卷积核（保持时间细节），频率上使用非常大的卷积核（长距离相关性）


 - 轮廓分支（Contour）

输入：(B, 8, T, 216)

操作为一个 Conv2d(8→1, kernel=1x1) 将通道数压缩到 1，通过 Sigmoid 函数输出概率值

输出：contour 后验概率，形状为 (T, 216)，其中 T 是时间帧数。
每个格子表示在对应时间和频率附近存在音高能量的概率

 - 音符分支（Note）

输入：直接使用轮廓分支中的logits,形状(1, T, 216)

输出note 后验概率（粗分辨率的音符激活图），形状为 (T, 72)。
每个格子表示在对应时间、对应半音上音符被激活的概率（即该音符存在的概率）。

操作为一个 Conv2d(1→1, kernel=7x7, stride=(1, 3))，通过 Sigmoid 输出概率。

 - 起始点分支(Onset)

输入：原始 HCQT（8 个谐波，216 个频点）。

操作：第一个卷积层 Conv2d(8→32, kernel=5x5, stride=(1,3))，接着BatchNorm 和 ReLU,然后将该特征图与音符分支的 logits（来自 Yp_logits 经降采样后但未经过 Sigmoid 的 note logits）在通道维拼接，得到 33 个通道。最后经过 Conv2d(33→1, kernel=3x3) + Sigmoid。

输出：onset 后验概率，形状为 (T, 72)。
每个格子表示在对应时间、对应半音上有一个新音符开始的概率。

 - **损失函数**

 **我对这部分进行了一些改进**

 **最开始，我发现模型会产生严重的过拟合，主要表现为音符数量非常多。虽然这符合我的本意（表现力增强），但是声音会变得很杂乱。这里我给损失函数加了一个惩罚项**

 ```python
 l_density = local_density_penalty(out["note"], window_frames, target_density)
 ```
 对 note 输出形状 (B, T, 72)，沿时间轴每个滑动窗口内的总激活（所有音高概率之和）求和。惩罚 max(0, window_sum - target_density)^2 的均值。

 **这个window_frames怎么取？**

 **我的处理方法是，对于训练集中的每一段音频，用librosa计算出bpm，通过bpm计算该乐曲1/16拍的时间，以此作为`window_frames`**

 **根据我的测试，这样操作之后，模型隐式地“学会”了大致判断乐曲的bpm，从而使得输出内容有一定的节奏感，并且声音不那么杂乱，也有效防止了过拟合**
 
##### 3、后处理部分
 - 概率平滑

 输入note 后验概率矩阵，形状 (T, 72)，值域 [0,1]。操作为，沿时间轴（帧维度）进行低通滤波，例如使用均匀滤波（moving average）或中值滤波，窗口大小通常为 3帧。可以消除模型预测中的随即抖动，不会因为短暂的概率低谷导致音符内部断裂。

 - 阈值切分音符

 两个参数：`onset_threshold`判断音符开始
 `frame_threshold`判断音符持续

 初步的音符事件列表，每个事件包含 (音高索引, 起始帧, 结束帧, 平均概率)。平均概率暂时用该区间内 note 概率的均值。

 - 合并短间隙（相同音高）
 由于阈值切分可能会将原本连续的音符（因中间短暂低于阈值）切成两段，或者模型在音符中间产生小的置信度低谷，导致一个长音符被分成多个短音符。该步骤将这些相近的音符合并成一个。
 - 计算每个音符的平均概率
 - **力度映射**
 代码：
 ```python
 velocity = (p - threshold) / (1 - threshold) * max_velocity
 velocity = max(1, min(max_velocity, int(round(velocity))))
 ```
 **这又是一个改进的点。原来的推理过程中，所有音符的力度是一样的。这里让概率高的音符获得大的力度，增强了midi的表现力，同时低概率的音符变轻，进一步达成了`音符数变多但是不会变吵`的目的**
 - 输出midi文件

### 三

#### 其他要点

使用的数据集：Slakh

由于训练数据不够多（其实对于25k的参数量来讲也不少了）训练时采用了数据增强策略。

训练中的超参数：见训练代码



