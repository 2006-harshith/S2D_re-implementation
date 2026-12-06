This repository is an **modification** of the implementation of:

> **From Static to Dynamic: Adapting Landmark-Aware Image Models for Facial Expression Recognition in Videos (S2D)**  
> _Yin Chen, Jia Li, Shiguang Shan, Meng Wang, and Richang Hong_ (IEEE Trans. Affective Comput., 2025)  
> Official Repository: [MSA-LMC/S2D](https://github.com/MSA-LMC/S2D)

## My modifications and changes:

Implemented **S2D-Mamba** to replace quadratic self-attention and local spatial fusion with selective State Space Models (SSMs) for Dynamic Facial Expression Recognition (DFER):

<img src="review3/mamba_implementation_architecture.png" width="80%" alt="mamba_implementation_architecture.png" >

- Implemented Mamba state-space modules (`mamba.py`) and integrated them into the S2D architecture (`model_finetuning.py`) and fine-tuning pipeline (`run_class_finetuning.py`, `scripts/ft_dfew_mamba.sh`).
- Added `TMAdapter_Mamba` using a bidirectional 1D SSM at Layer 11 to capture temporal dynamics across sampled video frames with linear complexity.
- Added `MCP_Mamba` using 2D spatial bidirectional Mamba at Layer 11 to fuse visual and MobileFaceNet landmark-aware tokens across spatial patches while retaining Layers 0–10 of the S2D backbone.
- Evaluated S2D-Mamba vs. the S2D baseline on DFEW (Split 1) over 100 epochs with multi-view testing (71.08% WAR and 56.02% UAR vs. baseline 71.37% WAR and 56.42% UAR).
- Added plotting and documentation utilities (`review3/plot_loss_curve.py`, `review3/plot_war_uar_curve.py`, `review3/readme_review3.md`) for training curves, per-class metrics, and reproducibility.

## Experimental Results (DFEW Split 1, 100 Epochs)

Evaluated on multi-view testing (2 temporal segments x 2 spatial crops, 9,364 test evaluations across 2,340 clips):

<table>
  <thead>
    <tr>
      <th>Metric</th>
      <th>S2D-Mamba (Ours)</th>
      <th>S2D Baseline</th>
      <th>Delta</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>Test WAR</td>
      <td>71.08%</td>
      <td>71.37%</td>
      <td>-0.29%</td>
    </tr>
    <tr>
      <td>Test UAR</td>
      <td>56.02%</td>
      <td>56.42%</td>
      <td>-0.40%</td>
    </tr>
    <tr>
      <td>Best Validation Accuracy</td>
      <td>69.50% (ep 71)</td>
      <td>70.44% (ep 83)</td>
      <td>-0.94% (converged 12 ep earlier)</td>
    </tr>
    <tr>
      <td>Minimum Validation Loss</td>
      <td>0.9602 (ep 96)</td>
      <td>—</td>
      <td>—</td>
    </tr>
    <tr>
      <td>Macro F1 Score</td>
      <td>0.5588</td>
      <td>0.5616</td>
      <td>-0.0028</td>
    </tr>
    <tr>
      <td>Weighted F1 Score</td>
      <td>0.6933</td>
      <td>0.6975</td>
      <td>-0.0042</td>
    </tr>
  </tbody>
</table>

### Per-Class Accuracy (S2D-Mamba vs. Baseline)

<table>
  <thead>
    <tr>
      <th>Emotion Class</th>
      <th>Test Samples</th>
      <th>S2D-Mamba Acc (%)</th>
      <th>Baseline Acc (%)</th>
      <th>Delta</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>Happy</td>
      <td>489</td>
      <td>91.62%</td>
      <td>91.41%</td>
      <td>+0.21%</td>
    </tr>
    <tr>
      <td>Sad</td>
      <td>379</td>
      <td>76.25%</td>
      <td>74.93%</td>
      <td>+1.32%</td>
    </tr>
    <tr>
      <td>Neutral</td>
      <td>534</td>
      <td>76.40%</td>
      <td>74.16%</td>
      <td>+2.24%</td>
    </tr>
    <tr>
      <td>Angry</td>
      <td>435</td>
      <td>72.64%</td>
      <td>76.96%</td>
      <td>-4.32%</td>
    </tr>
    <tr>
      <td>Surprise</td>
      <td>294</td>
      <td>59.18%</td>
      <td>60.88%</td>
      <td>-1.70%</td>
    </tr>
    <tr>
      <td>Fear</td>
      <td>181</td>
      <td>16.02%</td>
      <td>16.57%</td>
      <td>-0.55%</td>
    </tr>
    <tr>
      <td>Disgust</td>
      <td>29</td>
      <td>0.00%</td>
      <td>0.00%</td>
      <td>0.00%</td>
    </tr>
  </tbody>
</table>
---

<br>
<br>

# From Static to Dynamic: Adapting Landmark-Aware Image Models for Facial Expression Recognition in Videos

🔥 **[TAFFC 2025 Best Paper Award]**

🔥 **[Recognized as a Highly Cited Paper by Web of Science (Top 1%)]**

> [Link to IEEE Xplore](https://ieeexplore.ieee.org/document/10663980), [Link to Arxiv](https://arxiv.org/abs/2312.05447)<br>
> Yin Chen$^{†}$, Jia Li$^{†∗}$, Shiguang Shan, Meng Wang, and Richang Hong

 <img width="1024" alt="image" src="https://github.com/user-attachments/assets/c629e924-cec2-46c9-9e9a-369b4e6d0aef">

## 📰 News

**[2026.08.12]** 🎉🎉Our new paper [SSM](https://github.com/MSA-LMC/SSM) has been accepted by **IEEE Transactions on Affective Computing**! A novel Structured Semantic Mapping framework for bidirectional learning between Facial Action Units and Facial Expressions under heterogeneous datasets.

**[2026.08.09]** 🎉🎉Our new paper [CLAIP-Emo](https://github.com/MSA-LMC/CLAIP-Emo) has been accepted by **IEEE Signal Processing Letters**! A simple yet very powerful audiovisual emotion recognition framework utilizing CLIP and CLAP with lightweight fine-tuning.

**[2026.7.18]** 🎉🎉🚀🚀Our work [S2D](https://github.com/MSA-LMC/S2D/tree/main) was selected as the **2025 Best Paper Award** (the only one!), for **IEEE Transactions on Affective Computing** by the IEEE Computer Society Publications Board.

<img width="598" height="222" alt="image" src="https://github.com/user-attachments/assets/35775926-b750-428d-a9bf-893e64779941" />

**[2025.9.15]** Our new paper **(the next version of S2D) [S4D](https://github.com/MSA-LMC/S4D/tree/main) has been accepted by IEEE Transactions on Affective Computing**.

**[2025.9.15]** S2D has been recognized as a **Highly Cited Paper** by Clarivate.

**[2024.9.5]** The fine-tuned checkpoints are available.

**[2024.9.2]** The code and pre-trained models are available.

**[2024.8.28]** The paper is accepted by IEEE Transactions on Affective Computing.

**[2023.12.5]** ~~Code and pre-trained models will be released here~~.

## 🚀 Main Results

### Dynamic Facial Expression Recognition

<img width="1024" alt="image" src="https://github.com/user-attachments/assets/2144837d-9fd5-4f88-8447-1f6049b38e9a">

<img width="1024" alt="image" src="https://github.com/user-attachments/assets/4a80731e-666e-4cef-9f74-5f794eea7116">

### Static Facial Expression Recognition

<img width="1024" alt="image" src="https://github.com/user-attachments/assets/89a47ea3-1036-4124-927c-563af8007d1f">

### Visualization

<img width="1024" alt="image" src="https://github.com/user-attachments/assets/aea1385d-0d1b-4f5e-8775-087a30363751">

## Fine-tune with pre-trained weights

1、 Download the pre-trained weights from [baidu drive](https://pan.baidu.com/s/1J5eCnTn_Wpn0raZTIUCfgw?pwd=dji4) or [google drive](https://drive.google.com/file/d/1Y9zz8z_LwUi-tSFBAwDPZkVoyY6mhZlu/view?usp=drive_link) or [Huggingface](https://huggingface.co/cyinen/S2D/blob/main/pretrain-AffectNet-7.pth), and move it to the ckpts directory.

2、 Run the following command to fine-tune the model on the target dataset.

```bash
conda create -n s2d python=3.9
conda activate s2d
pip install -r requirements.txt
bash run.sh
```

## 📋 Reported Results and Fine-tuned Weights

The fine-tuned checkpoints can be downloaded from [Baidu Drive](https://pan.baidu.com/s/1Xz5j8QW32x7L0bnTEorUbA?pwd=5drk) or [Huggingface](https://huggingface.co/cyinen/S2D).

<table border="1" cellspacing="0" cellpadding="5">
    <tr>
        <th rowspan="2">Datasets</th>
        <th colspan="2">w/o oversampling</th>
        <th colspan="2">w/ oversampling</th>
    </tr>
    <tr>
        <th>UAR</th>
        <th>WAR</th>
        <th>UAR</th>
        <th>WAR</th>
    </tr>
    <tr><td colspan="5" style="text-align: center;">FERV39K</td></tr>
    <tr>
        <td>FERV39K</td>
        <td>41.28</td>
        <td>52.56</td>
        <td>43.97</td>
        <td>46.21</td>
    </tr>
    <tr><td colspan="5" style="text-align: center;">DFEW</td></tr>
    <tr>
        <td>DFEW01</td>
        <td>61.56</td>
        <td>76.16</td>
        <td>64.80</td>
        <td>75.35</td>
    </tr>
    <tr>
        <td>DFEW02</td>
        <td>59.93</td>
        <td>73.99</td>
        <td>62.54</td>
        <td>72.53</td>
    </tr>
    <tr>
        <td>DFEW03</td>
        <td>61.33</td>
        <td>76.41</td>
        <td>66.47</td>
        <td>75.87</td>
    </tr>
    <tr>
        <td>DFEW04</td>
        <td>62.75</td>
        <td>76.31</td>
        <td>66.03</td>
        <td>74.48</td>
    </tr>
    <tr>
        <td>DFEW05</td>
        <td>63.51</td>
        <td>77.27</td>
        <td>67.43</td>
        <td>76.80</td>
    </tr>
    <tr>
        <td>DFEW</td>
        <td>61.82</td>
        <td>76.03</td>
        <td>65.45</td>
        <td>74.81</td>
    </tr>
    <tr><td colspan="5" style="text-align: center;">MAFW</td></tr>
    <tr>
        <td>MAFW01</td>
        <td>32.78</td>
        <td>46.76</td>
        <td>36.16</td>
        <td>44.21</td>
    </tr>
    <tr>
        <td>MAFW02</td>
        <td>40.43</td>
        <td>55.96</td>
        <td>41.94</td>
        <td>51.22</td>
    </tr>
    <tr>
        <td>MAFW03</td>
        <td>47.01</td>
        <td>62.08</td>
        <td>48.08</td>
        <td>61.48</td>
    </tr>
    <tr>
        <td>MAFW04</td>
        <td>45.66</td>
        <td>62.61</td>
        <td>47.67</td>
        <td>60.64</td>
    </tr>
    <tr>
        <td>MAFW05</td>
        <td>43.45</td>
        <td>59.42</td>
        <td>43.16</td>
        <td>58.55</td>
    </tr>
    <tr>
        <td>MAFW</td>
        <td>41.86</td>
        <td>57.37</td>
        <td>43.40</td>
        <td>55.22</td>
    </tr>
</table>

## ✏️ Citation

If you find this work helpful, please consider citing:

```bibtex
@ARTICLE{10663980,
  author={Chen, Yin and Li, Jia and Shan, Shiguang and Wang, Meng and Hong, Richang},
  journal={IEEE Transactions on Affective Computing},
  title={From Static to Dynamic: Adapting Landmark-Aware Image Models for Facial Expression Recognition in Videos},
  year={2024},
  volume={},
  number={},
  pages={1-15},
  keywords={Adaptation models;Videos;Computational modeling;Feature extraction;Transformers;Task analysis;Face recognition;Dynamic facial expression recognition;emotion ambiguity;model adaptation;transfer learning},
  doi={10.1109/TAFFC.2024.3453443}}

@ARTICLE{11207542,
  author={Chen, Yin and Li, Jia and Zhang, Yu and Hu, Zhenzhen and Shan, Shiguang and Wang, Meng and Hong, Richang},
  journal={IEEE Transactions on Affective Computing},
  title={Static for Dynamic: Towards a Deeper Understanding of Dynamic Facial Expressions Using Static Expression Data},
  year={2025},
  volume={},
  number={},
  pages={1-15},
  keywords={Videos;Adaptation models;Face recognition;Transformers;Semantics;Multitasking;Computer vision;Spatiotemporal phenomena;Correlation;Emotion recognition;Dynamic facial expression recognition;mixture of experts;self-supervised learning;vision transformer},
  doi={10.1109/TAFFC.2025.3623135}}

@article{chen2026claip,
  title={CLAIP-Emo: Parameter-Efficient Adaptation of Language-Supervised Models for In-the-Wild Audiovisual Emotion Recognition},
  author={Chen, Yin and Li, Jia and Hu, Jinpeng and Hu, Zhenzhen and Hong, Richang},
  journal={IEEE Signal Processing Letters},
  year={2026},
  publisher={IEEE}
}


```

## Star History

[![Star History Chart](https://api.star-history.com/svg?repos=MSA-LMC/S2D&type=Date)](https://star-history.com/#MSA-LMC/S2D&Date)
