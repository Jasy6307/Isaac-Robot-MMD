# Aster 61 电子琴

琴身宽约 98.1 厘米，36 个白键、25 个黑键，音域为 C2–C7（MIDI 36–96）。每个琴键都有独立的 PhysX 碰撞体和铰链，松手后由弹簧回弹。

## 在 Isaac Sim 弹奏

在项目根目录的 Isaac Sim Python 环境中运行：

```powershell
python -m source.electronic_piano.preview
```

- 鼠标左键可单击琴键，也可按住横向拖动连弹。
- 电脑键盘默认由 `Z` 开始弹 C3、`Q` 开始弹 C4，字母键和穿插的数字键按半音排列。窗口左下角有键位提示。
- 用 `←` / `→` 切换八度。最低档的 `Z` 是 C2，最高档的 `I` 是 C7。按住 `Space` 延音，可以同时弹多个音。

日常预览采用固定的 960×600 视口、RTX Minimal 纹理漫反射和 6 个 Kit CPU 工作线程的上限。`--snapshot` 会以 1536×960 抓取初始画面，随后回到日常预览分辨率。

预览的仿真时间按实际经过的时间推进，实时系数目标为 1。窗口更新上限为 60 Hz，PhysX 保持 240 Hz 的固定步长。卡顿时，每次更新最多补算约 250 毫秒的物理时间，超过这段时间的卡顿可能让物理落后。

## 导入其他场景

`assets/electronic_piano/Aster61.usdc` 是自带材质的米制、Z 轴向上资产，可作为 USD 引用导入。`Aster61_Studio.usda` 是带桌面、镜头和 PhysX 设置的示例场景。面板上的旋钮和按钮作为模型细节，发声和演奏输入由预览程序提供。

在自定义 PhysX 场景中，可以把 `PhysicalKeyboard` 接到仿真步回调。仿真启动后调用 `connect(stage_id)`，随后每次仿真步完成时调用 `step(dt)`。它从琴键转角和下压速度触发 `PianoAudio`，因此机器人或其他带碰撞体的物体也能触发对应音符。

## G1+ 灵巧手演奏场景

`assets/electronic_piano/G1_Aster61.usda` 引用项目的 G1+、O6 灵巧手和 Aster 61。骨盆固定在琴凳位置，腿、臂和手指保留物理关节。两只手的食指分别对准 A3 白键和 C♯5 黑键。弹琴场景中，O6 两手的四指屈曲限速为 1.3 rad/s。琴声取自碰撞造成的实际键程。

琴架台面离地 64 厘米，白键面约 69.3 厘米。预览默认使用左侧头部相机，安装位置和朝向取自模型的 `camera_left_reference_link`，仿真镜头水平视场约 93°。坐姿演奏场景通过腰部和颈部的位置驱动抑制双臂快速运动造成的相机摆动。

```powershell
python -m source.electronic_piano.g1_preview --demo
```

- `1` 让左手食指弹一下，`4` 让右手食指弹一下。`Enter` 重播左右手和双手同时按键的演示。
- `F5` 查看全景，`F6` 查看手部特写，`F7` 切回头部相机。也可用 `--view overview` 启动全景。鼠标和电脑键盘可以直接弹琴。
- `F8` 让左手食指弹奏完整的《小星星》主旋律。也可用 `python -m source.electronic_piano.g1_preview --song twinkle` 启动后自动演奏。
- `F9` 以每分钟 112 拍演奏约 20 秒的《铃儿响叮当》副歌。右手从拇指到小指依次负责 D、E、F♯、G、A，左手沿分解和弦换把，中指按黑键。换指时下一指独立提前抬起，再配合腕部下压。各指提前量按琴键实际触发时间校准，半拍连击使用单独的提前量。较大的换把沿弧线给黑键留出间隙。启动后自动演奏可用 `python -m source.electronic_piano.g1_preview --song jingle-bells`。

短时测试可以给 `--demo` 或 `--song` 加 `--exit-after-playback`，演奏结束后程序会关闭窗口并退出。

### O30 对比场景

`G1_O30_Aster61.usda` 沿用 O6 场景的 G1+ 层级、腕部安装点、琴键、座位和相机，并在 `Geometry`、`Physics` 下替换手部模型。O6 两手的四指屈曲限速 1.3 rad/s 也写入了 G1+ 的共享 USD 层。

```powershell
python -m source.electronic_piano.g1_preview --hands o30 --song jingle-bells --view fingers --exit-after-playback
```

O30 使用 [LinkerHand 官方 URDF 与 CAD](https://github.com/linker-bot/linkerhand-urdf/tree/49f26021b0a91ff5c33150df22970c07bb548672/O30)，许可随 USD 保存在 `assets/electronic_piano/LICENSE-LinkerHand-O30.txt`。仿真将 URDF 的质量和惯量按每手 730 g 等比换算，并根据公开速度规格设置弯曲轴。每根手指的下按与换位均按 O30 的碰撞几何拟合，仍由实际键程触发琴声。使用 `--hands o30` 时可按 `F9` 重播这段 112 BPM 演奏。
