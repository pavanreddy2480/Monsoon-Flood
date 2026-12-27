# Seeing Floods Through Clouds: the project, explained simply

This document explains the whole project from the problem to the results. Each section starts with a simple idea and then gives the real details. You don't need to know anything about satellites or AI to follow it.

> **The main results**
>
> - **Use both satellites.** When half of the image is cloudy, using both is about 10 points better than using either one alone ([Section 12](#12-what-we-have-found)).
> - **Train on many floods and real clouds.** On 7 new floods, this raised the score under real cloud from 68.1 to 85.6 ([Section 13](#13-harder-tests-real-clouds-new-floods-and-earlier-methods)).
> - **The network design matters much less.** Our cross-attention ties with a simpler way of joining the two images.

**Contents**

1. [The problem](#1-the-problem)
2. [Our idea](#2-our-idea)
3. [The whole project on one page](#3-the-whole-project-on-one-page)
4. [The data: what we have](#4-the-data-what-we-have)
5. [A real sample, down to the numbers](#5-a-real-sample-down-to-the-numbers)
6. [Preparing the data](#6-preparing-the-data)
7. [Making pretend clouds](#7-making-pretend-clouds)
8. [How the data goes into the model](#8-how-the-data-goes-into-the-model)
9. [The five models](#9-the-five-models)
10. [How the model learns](#10-how-the-model-learns)
11. [How we check the model](#11-how-we-check-the-model)
12. [What we have found](#12-what-we-have-found)
13. [Harder tests: real clouds, new floods and earlier methods](#13-harder-tests-real-clouds-new-floods-and-earlier-methods)
14. [Using it on a real monsoon in Bihar](#14-using-it-on-a-real-monsoon-in-bihar)
15. [How we get insights from the data](#15-how-we-get-insights-from-the-data)
16. [Limitations](#16-limitations)
17. [Small dictionary](#17-small-dictionary)

---

## 1. The problem

**Simple idea:** when it floods, we want a map that shows where the water is. But floods come with rain, and rain comes with clouds. The clouds hide the ground from the camera.

Two kinds of satellite can help. Each has one strength and one weakness.

```
      SENTINEL-2 (a camera)                 SENTINEL-1 (a radar)

            [camera]                              [radar]
               |                                   |  ^
               v                             sends |  | listens for
         ~~~~ CLOUD ~~~~                     a ping v  | the echo
               X  blocked!                   ~~~~ CLOUD ~~~~
                                                   |  ^  passes through
        ____ground____                       ____ground____

  + Water is easy to recognise          + Works through cloud and at night
  - Sees nothing under cloud            - Grainy, and harder to read
```

**Problem statement:** *build a model that looks at a radar image and an optical (camera) image of the same place, and marks every pixel as "water" or "not water". It should keep working when clouds hide some or all of the optical image.*

We want to answer four questions:

| # | Question |
|---|---|
| 1 | Is using both satellites, joined with cross-attention, better than using one, or joining them in a simpler way? |
| 2 | What happens to the accuracy as clouds cover 0%, 25%, 50%, 75% and 100% of the image? |
| 3 | Which kind of training label teaches the model best? |
| 4 | Can we use the model to map how long land stayed flooded in a real Indian monsoon? |

The first results raised three more questions, about real clouds, new Indian floods and earlier methods. [Section 13](#13-harder-tests-real-clouds-new-floods-and-earlier-methods) answers those.

---

## 2. Our idea

**Simple idea:** imagine two friends describing a place to you.

- **Olly (optical)** has great eyesight, but can't see through fog.
- **Rada (radar)** can feel the shape of things through fog, but her description is a bit fuzzy.

You would listen mostly to Olly on a clear day and mostly to Rada on a foggy day. If only half of the place is foggy, you would choose **spot by spot**.

```
        Clear spot                          Cloudy spot

   Olly: "That's water!"  <-- trust    Olly: "I see white..."  <-- ignore
   Rada: "Feels flat."    <-- helps    Rada: "Feels flat."     <-- trust
            |                                   |
            v                                   v
          WATER                               WATER
```

Our model learns to do this. The part that decides how much to trust Olly at each spot is called the **reliability gate**. The part that lets the two friends compare notes is called **cross-attention**.

---

## 3. The whole project on one page

```
 +--------------------------- 1. COLLECT -----------------------------+
 |  Radar images   Optical images   Land height   Labels (answers)    |
 +---------------------------------+----------------------------------+
                                   v
 +--------------------------- 2. PREPARE -----------------------------+
 |  Pack each place into one 10-layer stack.                          |
 |  Keep the training places and the test places apart.               |
 +---------------------------------+----------------------------------+
                                   v
 +------------------------- 3. MAKE HARDER ---------------------------+
 |  Flip and rotate. Add noise. Cover the optical image with          |
 |  pretend clouds that have real cloud shapes.                       |
 +---------------------------------+----------------------------------+
                                   v
 +------------------------- 4. ADD CLUES -----------------------------+
 |  9 radar-side clues, 11 optical-side clues (such as water indices) |
 +---------------------------------+----------------------------------+
                                   v
 +---------------------------- 5. TRAIN ------------------------------+
 |  Five models, from simple to our proposed one. The model guesses,  |
 |  is told how wrong it was, and adjusts. Thousands of times.        |
 +---------------------------------+----------------------------------+
                                   v
 +----------------------------- 6. TEST ------------------------------+
 |  On places it has never seen, with 0 to 100% cloud.                |
 +---------------------------------+----------------------------------+
                                   v
 +------------------------------ 7. USE ------------------------------+
 |  Bihar, June to October 2021: how long was each spot under water?  |
 +--------------------------------------------------------------------+
```

---

## 4. The data: what we have

### 4.1 The main dataset: Sen1Floods11

**Simple idea:** it's a big photo album of floods around the world. For each place, we have pictures from both satellites and an answer sheet that shows where the water is.

The album is cut into square pictures called **chips**.

```
   One chip
   +-----------------------+
   |                       |   512 pixels wide, 512 pixels tall
   |                       |   1 pixel  = about 10 m x 10 m of land
   |      512 x 512        |   1 chip   = about 5 km x 5 km
   |                       |   262,144 pixels in every chip
   +-----------------------+
```

There are two groups of chips, and the difference between them matters a lot:

```
                      Sen1Floods11: 4,830 chips
                                 |
              +------------------+-------------------+
              v                                      v
     HAND-LABELLED: 446                     WEAKLY LABELLED: 4,384
     A person drew the water.               A computer rule guessed the water.
     Few, but trustworthy.                  Many, but with mistakes.
     Like a teacher's answer key.           Like a classmate's quick answers.
```

> The proposal says 4,831 chips, with 4,385 weakly labelled. We count 4,384 weakly labelled chips in the released files, so we use that number.

### 4.2 What is stored for each chip

| File | What it is | Values inside | Hand chips | Weak chips |
|---|---|---|---|---|
| **S1** | Radar image, 2 layers: VV and VH | Echo strength in decibels (dB), such as -24.6 | yes | yes |
| **S2** | Optical image, 13 colour layers | Reflected light x 10,000, such as 1346 = 13.46% | yes | yes |
| **LabelHand** | Water drawn by a person | 1 water, 0 not water, -1 unknown | yes | |
| **S1OtsuLabel** | Water guessed from radar by a rule | 1 / 0 / -1 | yes | yes |
| **S2IndexLabel** | Water guessed from optical by a rule | 1 / 0 / -1 | | yes |
| **JRCWater** | Water that is there in normal times, such as rivers | 1 / 0 | yes | |

(The table lists the files we use.)

We also add one more source, the **Copernicus elevation map**, which gives the height of the land. Water collects in low, flat places, so height is a useful clue.

### 4.3 What the radar layers mean

**Simple idea:** shine a torch at a mirror from the side, and the light bounces away from you, so the mirror looks dark. Shine it at a bush, and light scatters everywhere, including back to you.

```
     CALM WATER (dark)          ROUGH LAND (bright)

     ping \      / echo          ping \  ^ some echo
           \    /  goes away           \ | comes back
            \  /                        \|/
     ________\/________          ___/\/\/\/\____
```

- **VV** is the echo that comes back in the same direction of wave as we sent. It's the main clue for open water.
- **VH** is the echo that comes back turned sideways. Plants cause a lot of this, so it helps to tell plants from bare ground and water.
- Both are measured in **dB**. The scale is negative here, and **a lower number means a weaker echo**. -25 dB is very dark (probably calm water) and -8 dB is much brighter (probably land).

### 4.4 What the optical layers mean

The camera records many "colours", and some are invisible to our eyes. We use six of the 13:

| Band | Colour | Why it helps |
|---|---|---|
| B2 | Blue | Water reflects some of it |
| B3 | Green | Water reflects some of it |
| B4 | Red | Shows muddy water and soil |
| B8 | Near infrared (invisible) | Plants are very bright, water is dark |
| B11 | Short-wave infrared 1 (invisible) | Water is almost black |
| B12 | Short-wave infrared 2 (invisible) | Water is almost black |

### 4.5 Where the chips come from, and how we split them

**Simple idea:** you can't test a student with the same questions they practised. So we keep three separate piles.

```
   PRACTICE (train)        PRACTICE EXAM (validation)       FINAL EXAM (test)
   The model learns        We choose settings with it.      Used only for the
   from these.                                              final score.
```

| Event | Train (hand) | Validation (hand) | Test (hand) | Bolivia test (hand) | Train (weak) |
|---|---:|---:|---:|---:|---:|
| Ghana | 31 | 11 | 11 | | 181 |
| India | 40 | 14 | 14 | | 467 |
| Mekong | 18 | 6 | 6 | | 1,353 |
| Nigeria | 10 | 4 | 4 | | 109 |
| Pakistan | 16 | 6 | 6 | | 249 |
| Paraguay | 39 | 14 | 14 | | 316 |
| Somalia | 15 | 5 | 6 | | 129 |
| Spain | 18 | 6 | 6 | | 146 |
| Sri Lanka | 24 | 9 | 9 | | 190 |
| USA | 41 | 14 | 14 | | 486 |
| Colombia | | | | | 534 |
| Bolivia | | | | 15 | not used |
| **Total** | **252** | **89** | **90** | **15** | **4,160** |

Two safety rules stop the model from "cheating":

1. **Bolivia is a surprise test.** The model never sees Bolivia in training. That's why we drop its 224 weak chips (4,384 - 224 = 4,160).
2. **No overlap.** The code drops any weak chip that covers the same ground as a validation, test or Bolivia chip. We checked the map positions of all chips, and there is no such overlap.

### 4.6 A second dataset with real clouds: C2S-MS Floods

**Simple idea:** the first album has almost no clouds in the parts we can score. This second album has real clouds, and somebody has marked where they are.

```
   C2S-MS Floods: 900 chips, 18 floods
                  |
       +----------+-----------+
       v                      v
   11 floods              7 floods
   also in the            completely new
   first dataset          (455 chips)
       |                      |
       v                      v
   can be used            used only
   for training           for TESTING
```

| What it has | Why we need it |
|---|---|
| Radar and optical images of the same place | Same kind of input as the first dataset |
| A **cloud label**: where the real clouds and their shadows are | We can score only the cloudy parts |
| A **water label drawn on the radar image** | Radar sees through cloud, so we know where the water is *under* the cloud |

Here is one of its chips from Assam. Clouds and shadows cover about 60% of it:

![A real cloudy chip: optical image, cloud label, radar image and water label](images/real_cloud_chip.png)

The optical image is mostly hidden, but the river is still easy to see in the radar image. We use this dataset in [Section 13](#13-harder-tests-real-clouds-new-floods-and-earlier-methods).

---

## 5. A real sample, down to the numbers

This is the real chip `India_399883`, from Assam. It is one of the 14 Indian test chips.

![One chip shown as radar, optical, hand label, permanent water and relief](images/sample_chip.png)

**How to read it**

- **Radar:** the river is dark because the ping bounced away.
- **Optical:** the river is brown because it is full of mud.
- **Hand label:** 52% of this chip is water. This is the answer the model must learn to give.
- **Permanent water:** only part of that water is there in normal times. The rest is likely to be flood water, or a river channel that has moved.
- **Relief:** the black areas are low and flat.

### Zooming in: an image is just a grid of numbers

Here are two tiny 5 x 5 pixel windows from the radar VV layer of this chip, in dB:

```
        IN THE RIVER                          ON THE LAND

  -28.4 -29.8 -29.8 -29.3 -28.2        -10.7  -8.5  -7.6  -8.5  -7.1
  -24.1 -25.4 -25.4 -27.8 -30.9         -8.9  -8.4  -8.5  -8.2  -7.6
  -27.1 -24.6 [-24.6] -22.6 -21.3       -7.1  -7.9 [-8.7] -7.1  -7.3
  -35.0 -26.7 -26.7 -20.5 -18.5         -5.4  -5.9  -7.4  -6.5  -6.3
  -24.3 -23.8 -23.8 -21.0 -19.6         -4.6  -4.4  -6.5  -6.7  -5.9

  weak echo = dark = water             strong echo = bright = land
```

The river window is all water, yet its values jump from -18.5 to -35.0. That graininess is called **speckle**, and it's why radar is harder to read.

### The two marked pixels, in full

| Layer | River pixel | Land pixel | What it tells us |
|---|---:|---:|---|
| Radar VV (dB) | -24.6 | -8.8 | The river echo is much weaker |
| Radar VH (dB) | -29.7 | -14.5 | Same story |
| B2 Blue | 1338 | 1006 | |
| B3 Green | 1346 | 934 | |
| B4 Red | 1385 | 597 | Muddy water is bright in red |
| B8 Near infrared | 982 | 2487 | Plants on land shine here |
| B11 Short-wave IR 1 | **60** | **1824** | Water soaks up almost all of it |
| B12 Short-wave IR 2 | **24** | **744** | Same |
| **Hand label** | **1 (water)** | **0 (not water)** | The answer |

You can already see how a model could learn the difference. In [Section 6](#6-preparing-the-data) we follow these two pixels through the pipeline.

---

## 6. Preparing the data

### 6.1 Pack each chip into one neat stack

**Simple idea:** instead of opening many big files again and again, we pack each place once into a small lunch box with 10 layers.

```
   S1 file (2 layers)  ---+
                          |      +----------------------------------+
   S2 file (6 of 13)   ---+--->  | layer 0-1 : VV, VH               |
                          |      | layer 2-7 : B2 B3 B4 B8 B11 B12  |
   Height map          ---+      | layer 8-9 : relief, slope        |
                                 +----------------------------------+
                                   10 x 512 x 512, each value 0-255
```

The download is about 35 GB, and the packed version is about 12 GB. Every value is stored as a whole number from 0 to 255:

| Layers | How we squeeze them | Why |
|---|---|---|
| VV, VH | Straight scaling of a fixed dB range (VV: -35 to 5, VH: -42 to 3) | The steps are under 0.2 dB, far smaller than speckle |
| Optical | Square root, then scaling | Keeps fine detail in dark areas, where the water is |
| Relief, slope | Square root, limited to 50 m and 30 degrees | Keeps fine detail in flat areas, where floods happen |

In the radar and optical layers, **0 is reserved for "no data"**.

Our two pixels become:

```
                VV   VH |  B2  B3  B4  B8 B11 B12 | relief slope
  River pixel:  67   71 |  94  94  96  81  21  13 |   0      0
  Land pixel : 168  156 |  82  79  63 128 109  70 | 119    136
```

### 6.2 Add clues (feature engineering)

**Simple idea:** a detective doesn't only collect facts, but combines them into clues. We do the same by combining layers in ways that make water stand out.

**The 9 radar-side clues**

| # | Clue | How it's made | Why |
|---|---|---|---|
| 1 | VV | As measured | Calm water is dark |
| 2 | VH | As measured | Separates plants from smooth surfaces |
| 3 | VV - VH | Subtract | Compares the two echoes |
| 4 | VV mean | Average of 7 x 7 pixels | Calms the speckle |
| 5 | VH mean | Average of 7 x 7 pixels | Calms the speckle |
| 6 | VV std | How much the 7 x 7 pixels vary | Texture: highlights edges, such as shorelines |
| 7 | Relief | Height above the low parts of the chip | Water collects in low places |
| 8 | Slope | Steepness | Water doesn't sit on steep hills. Hills also cause dark radar shadows that look like water |
| 9 | Valid | 1 if there is radar data, 0 if not | Tells the model what is missing |

**The 11 optical-side clues**

| # | Clue | Formula | Why |
|---|---|---|---|
| 1-6 | B2, B3, B4, B8, B11, B12 | As measured | The basic colours |
| 7 | NDWI | (Green - NIR) / (Green + NIR) | Usually above 0 for water |
| 8 | MNDWI | (Green - SWIR1) / (Green + SWIR1) | Like NDWI, and better in muddy or built-up areas |
| 9 | NDVI | (NIR - Red) / (NIR + Red) | High for plants, low for water |
| 10 | AWEIsh | Blue + 2.5 Green - 1.5 (NIR + SWIR1) - 0.25 SWIR2 | Designed to separate water from shadow |
| 11 | Clear | 1 if the pixel is usable, 0 if it is missing or known to be cloudy | Tells the model what is missing |

**Worked example, MNDWI:**

```
  River pixel:  (1346 -   60) / (1346 +   60) = +0.91   ---> water!
  Land pixel :  ( 934 - 1824) / ( 934 + 1824) = -0.32   ---> not water
```

This is what the clues look like for the whole chip:

![Engineered features made from radar and optical layers](images/engineered_features.png)

Look at how clean the river is in **MNDWI**, and how much calmer **VV mean** is than **VV**.

### 6.3 Put everything on the same scale

**Simple idea:** VV is around -10 while B12 is around 0.1. If one friend shouts and another whispers, you only hear the shouter. So we turn everyone to the same volume.

```
   scaled value = (value - average) / typical spread
```

The averages come only from weak **training** chips, never from the test chips.

| | River pixel | Scaled | Land pixel | Scaled |
|---|---:|---:|---:|---:|
| VV | -24.6 | **-3.2** | -8.7 | **+0.4** |
| MNDWI | +0.91 | **+4.0** | -0.31 | **-0.7** |
| NDVI | -0.17 | **-1.9** | +0.62 | **+1.1** |

Now 0 means "average", and a large positive or negative number means "unusual". Missing pixels are set to exactly 0, so they don't push the model in either direction. (Packing rounds values slightly, so they can differ a little from the original file.)

---

## 7. Making pretend clouds

### 7.1 Why we need them

There's a catch in the data. When people drew the hand labels, they could only draw where the optical image was clear. So **every pixel we can score in this dataset is a clear one**, and we can't use it to measure how the model does under real cloud. (Later we add a second dataset with real clouds, see [Section 13](#13-harder-tests-real-clouds-new-floods-and-earlier-methods).)

**Simple idea:** if you want to know whether someone can walk through their room in the dark, you turn the lights off yourself. You already know where the furniture is. We already know where the water is, so we cover the picture ourselves and see whether the model still finds it.

```
   Clear chip + correct answer
              |
              |  cover only the OPTICAL image
              |  (radar sees through cloud, so it stays the same)
              v
   Cloudy chip + the same correct answer   --->  now we can score it
```

### 7.2 How we make them

1. Take **real cloud shapes** from Sentinel-2 images over India, June to September 2021.
2. Use different places for training clouds and test clouds, so the model can't memorise the shapes.
3. Grow or shrink each cloud until it covers exactly 25%, 50% or 75% of the chip.
4. Cover the optical image in one of two ways:

| Mode | What happens | Is the model told? | Real-life meaning |
|---|---|---|---|
| **Blanking** | Cloudy pixels are removed | Yes, the "clear" clue is 0 | A cloud detector found the clouds |
| **Realistic** | Pixels are painted as bright cloud, with haze and shadows | **No**, the "clear" clue stays 1 | A cloud detector missed the clouds |

![The same chip with 0 to 100 percent cloud in both modes](images/cloud_simulation.png)

### 7.3 Clouds come before clues

Clouds are added **before** we calculate NDWI and the other indices. In real life a cloud spoils those too. Here is our river pixel under a realistic cloud:

```
                    clear sky       under cloud
   Blue               0.13             0.66        very bright now
   MNDWI             +0.91            +0.17        the strong water clue has faded
   Radar VV          -24.6            -24.6        unchanged!
```

This is the whole reason for the project, in one pixel.

### 7.4 A mistake we found and fixed

In version 1, the realistic clouds were not fully solid. They let 3% of the ground show through, like thin curtains. The models learned to peek: the optical-only model scored 69% under "full" cloud, where it should see nothing.

In version 2 the clouds are fully solid, and the optical-only model drops to 4.9% under full cloud, as it should. The old scores are not used anywhere in this document. The notebook also runs a **leak check**: it puts the same cloud over two different places and stops with an error if the covered pixels are not identical.

---

## 8. How the data goes into the model

This is the full path for one training step:

```
  Packed chips on disk                         10 x 512 x 512, values 0-255
        |
        |  pick 24 chips; cut one random 256 x 256 square from each
        v
  Batch of crops                               24 x 10 x 256 x 256
        |
        |  flip / rotate at random            "a river is a river from any side"
        |  turn 0-255 back into dB and reflectance
        |  add a little random noise           "sensors are never perfect"
        |  cover the optical part with cloud
        |  calculate the clues
        |  put everything on the same scale
        v
  +-----------------------+     +-------------------------+
  | RADAR INPUT           |     | OPTICAL INPUT           |
  | 24 x 9 x 256 x 256    |     | 24 x 11 x 256 x 256     |
  +-----------+-----------+     +------------+------------+
              |                              |
              +--------------+---------------+
                             v
                          [ MODEL ]
                             |
                             v
  Water probability for every pixel            24 x 256 x 256, values 0 to 1
```

**How we choose the chips.** The Mekong event has 1,353 weak chips and Nigeria has 109. Picking blindly would make the model a Mekong expert. So chips from large events are picked less often per chip, and chips that contain water are picked more often.

**What happens to the optical image during training:**

```
   All training crops (not for the optical-only model)

   |======= 30% =======|======== 35% ========|======== 35% ========|
     optical removed      some cloud added       left clear
     completely           (5 to 100% cover)
```

This teaches the model never to depend on the optical image alone. The optical-only model skips the "removed completely" case, because it would have nothing to learn from.

In testing, the model sees full 512 x 512 chips.

---

## 9. The five models

### 9.1 Why five?

**Simple idea:** to show that a new recipe is good, you must taste it next to the simpler recipes.

| Model | What it gets | Why we need it | Size |
|---|---|---|---:|
| **SAR only** | Radar | Shows what radar can do alone. Clouds don't affect it | 24.5 M |
| **Optical only** | Optical | Shows the best case in clear sky, and how badly cloud hurts | 24.5 M |
| **Early fusion** | Both, stacked at the start | The simplest way to join them | 24.5 M |
| **Concatenation** | Both, with a separate reader for each | Shows what separate readers add | 46.6 M |
| **Cross-attention (ours)** | Both, with separate readers that compare notes, and a gate | Our proposed model | 48.2 M |

"SAR" is another name for this kind of radar. "M" means million adjustable numbers inside the model.

```
  SAR only          Optical only      Early fusion

   radar             optical          radar+optical
     |                  |                   |
  [reader]           [reader]            [reader]
     |                  |                   |
  [drawer]           [drawer]            [drawer]
     |                  |                   |
    map                map                 map


  Concatenation                 Cross-attention (ours)

  radar     optical             radar          optical
    |          |                  |               |
 [reader]  [reader]            [reader]       [reader]
    |          |                  |               |
    +--[glue]--+                  |   [GATE: trust?]
         |                        |               |
      [drawer]                    +<-- compare -->+
         |                             notes
        map                              |
                                      [drawer]
                                         |
                                        map
```

### 9.2 The basic building block: a U-Net

All five models are built on the **U-Net** shape. It has two halves:

- The **encoder** (the reader) looks at the picture in smaller and smaller versions. It loses fine detail but understands the big picture: "this is a river".
- The **decoder** (the drawer) builds the map back up to full size.
- **Skip connections** (the arrows across) hand the fine detail straight over, so the edges stay sharp.

```
  ENCODER (understand)                               DECODER (draw)

  input 256x256                                      map 256x256
     |                                                    ^
     v                                                    |
  128x128,  64 channels ------ skip ------------>  128x128,  48
     |                                                    ^
     v                                                    |
   64x64,   64 channels ------ skip ------------>   64x64,   64
     |                                                    ^
     v                                                    |
   32x32,  128 channels ------ skip ------------>   32x32,  128
     |                                                    ^
     v                                                    |
   16x16,  256 channels ------ skip ------------>   16x16,  256
     |                                                    ^
     v                                                    |
    8x8,   512 channels ----------------------------------+
```

The encoder is a **ResNet-34**, a well-known image network. It starts with knowledge from ImageNet, a huge collection of everyday photos. It already knows edges, shapes and textures, so it learns water faster. It's like teaching someone to read maps when they can already see.

### 9.3 Our model: cross-attention with a reliability gate

```
     RADAR INPUT (9 clues)                       OPTICAL INPUT (11 clues)
            |                                              |
     +------v-------+                              +-------v------+
     | Radar        |                              | Optical      |
     | encoder      |                              | encoder      |
     +--+--------+--+                              +-------+------+
        |        |                                         |
        |        |            +-----------------+          |
        |        +----------->| RELIABILITY GATE|<---------+
        |                     | "Can I trust    |
        |                     |  this spot?"    |
        |                     |  0 = no, 1 = yes|
        |                     +--------+--------+
        |                              | trust map
        v                              v
  +------------------------------------------------------------+
  | JOIN THE TWO, at 5 sizes                                   |
  |                                                            |
  |  128x128   optical x trust, then glue                      |
  |   64x64    optical x trust, then glue                      |
  |   32x32    CROSS-ATTENTION  (1,024 spots compare notes)    |
  |   16x16    CROSS-ATTENTION  (  256 spots compare notes)    |
  |    8x8     optical x trust, then glue                      |
  +-----------------------------+------------------------------+
                                v
                         +-------------+
                         |   Decoder   |
                         +------+------+
                                v
                        WATER / NOT WATER
```

**Part 1: the reliability gate.** It looks at both images and gives each spot a trust score from 0 to 1. The optical information is multiplied by that score:

```
     optical says     trust      what the model hears
        0.9      x     1.0   =       0.90     clear: listen
        0.9      x     0.1   =       0.09     cloudy: almost silent
```

We made the clouds ourselves, so we know exactly where they are. That lets us **teach the gate directly**. In our first version nobody told the gate what its job was, and it gave 0.89 everywhere, cloud or no cloud. Now it gives 0.00 under cloud and 0.96 in clear areas.

**Part 2: cross-attention.** Each spot can ask the other image a question and collect the answer from the most helpful spots.

```
   A cloudy spot, seen by radar, asks:      "Which optical spots can help me?"

        optical spot A   (clear, similar river)   ---> listens a lot
        optical spot B   (clear, a forest)        ---> listens a little
        optical spot C   (under cloud)            ---> hardly listens (low trust)

   Answer = a mix of A, B and C, weighted by how useful each one is
```

It works in both directions: radar asks optical, and optical asks radar. The gate's trust score also lowers the weight of cloudy spots here.

*Why only at 32 x 32 and 16 x 16?* Every spot is compared with every other spot. At full size that is 65,536 spots, or more than 4 billion comparisons per image, which is far too slow.

**Part 3: the radar head.** During training, the radar encoder must also draw a small water map alone. This stops it from being lazy and leaning on the optical side, so it's ready when the clouds come. The concatenation model gets this helper too, so the comparison is fair. It is not used after training.

---

## 10. How the model learns

### 10.1 The learning loop

**Simple idea:** it's the "hot or cold" game. The model guesses, we say how wrong it was, and it changes itself a little. Then it tries again.

```
        +--------------------------------------------+
        |                                            |
        v                                            |
   [ 1. Guess the water map ]                        |
        |                                            |
        v                                            |
   [ 2. Compare with the label: the LOSS ]           |
        |                                            |
        v                                            |
   [ 3. Adjust millions of numbers a tiny bit ] -----+
                                         thousands of times
```

### 10.2 The loss: "how wrong was I?"

| Part | Simple meaning | Why |
|---|---|---|
| **Cross-entropy** | Checks each pixel, and punishes confident mistakes hardest | Gets each pixel right |
| **Dice** | Checks how well the whole water shape overlaps | Water is often a small part of the image. Without this, "no water anywhere" would look like a good answer |
| **Radar head loss** (x 0.3) | Is the radar-only map right? | Keeps radar strong |
| **Gate loss** (x 0.2) | Did the gate find the clouds? | Teaches the gate |

How cross-entropy punishes mistakes on a pixel that is really water:

```
   model says 90% water  -->  penalty 0.11   good
   model says 50% water  -->  penalty 0.69   unsure
   model says 10% water  -->  penalty 2.30   confident and wrong!
```

Pixels labelled **-1 (unknown) are skipped**, so the model is never punished where we don't know the answer.

### 10.3 Which answers do we learn from?

We have many quick answers (weak labels) and few good ones (hand labels). We try five ways of using them:

| Setting | Learns from | Simple meaning |
|---|---|---|
| `otsu` | Weak labels made from radar | Copy the radar robot |
| `s2` | Weak labels made from optical | Copy the optical robot |
| `agree` | Only pixels where both robots agree | Learn only the "sure" answers |
| `hand` | The 252 hand-labelled chips | Learn from the teacher |
| `ft` | `s2` first, then hand labels | Practise a lot, then get corrected by the teacher |

The two robots often disagree. Here is one weak chip from India:

![Radar label, optical label and their agreement for one chip](images/weak_labels.png)

In a random sample of 64 weak training chips, they disagreed on about **11%** of the pixels that both had labelled.

There's a fairness trap here. The radar robot's labels come from radar, so they favour the radar model. The optical robot's labels favour the optical model. That's why **we always test on hand labels**.

### 10.4 Training settings

| Setting | Value | Simple meaning |
|---|---|---|
| Batch | 24 crops | Looks at 24 pictures before each adjustment |
| Steps | 4,000 (weak), 3,000 (hand), 1,200 (fine-tuning) | How many adjustments |
| Learning rate | 0.0004, or 0.00008 for fine-tuning | Size of each adjustment. It warms up, then slowly shrinks |
| Encoder learning rate | Half of the above | Its ImageNet knowledge is useful, so change it gently |
| Optimiser | AdamW | The method that makes the adjustments |
| Weight averaging (EMA) | 0.998 | Keeps a smooth average of the model, which is steadier than the latest version |
| Seeds | 3 for the main settings | Train three times from different random starts, to see how much is luck |

**The main plan has 56 training runs.** Version 3 adds more, for the tests in [Section 13](#13-harder-tests-real-clouds-new-floods-and-earlier-methods):

```
   5 models x 3 label settings (hand, s2, ft) x 3 seeds   = 45
   our model with one part removed at a time              =  5
   3 models x 2 other label settings (agree, otsu)        =  6
                                                           ----
                                                            56
```

On Kaggle, two GPUs each train a different model at the same time. Progress is saved 8 times per run, so an interrupted run can continue.

---

## 11. How we check the model

### 11.1 The main score: IoU

**Simple idea:** put the model's water map on top of the true map. How much do they overlap?

```
      TRUTH          MODEL          COMPARE

     . . . .        . . . .        . . . .        # = both say water   5
     . W W .        . W W .        . # # .        m = missed           1
     . W W .        . W W W        . # # x        x = false alarm      1
     . W W .        . W . .        . # m .


                         both              5
        IoU  =  -----------------------  = --- = 71%
                both + missed + false       7
```

100% is perfect, and 0% means no overlap at all.

**Why not just count correct pixels?** If 95% of a picture is dry, a lazy model that always says "dry" gets 95% correct and finds no flood. Its water IoU is 0%, so IoU catches the trick.

We also report:

| Score | Question it answers |
|---|---|
| **Precision** | When the model says water, how often is it right? |
| **Recall** | Of all the real water, how much did it find? |
| **F1** | One number that balances the two |
| **Accuracy** | What share of all pixels is right? |

### 11.2 The tests

| Test | What it tells us |
|---|---|
| **90 test chips, clear sky** | Basic skill |
| **Same chips with 25, 50, 75 and 100% cloud** | Does it survive clouds? Every model gets exactly the same clouds |
| **Only the pixels under cloud** | Is it really coping, or just scoring on the clear part? |
| **14 India test chips** | How well does it do in India? |
| **15 Bolivia chips** | Does it work in a place it has never seen? |
| **Ablations** (remove one part at a time) | Did each part of the model help? |
| **Bootstrap** (re-draw the test chips 2,000 times) | Is a difference real, or luck from which chips were chosen? |
| **Two simple rules without AI** | Is AI needed at all? |

### 11.3 From probability to yes or no

The model gives a probability such as 0.7. We need a cut-off to turn it into "water" or "not water". We choose that cut-off on the **validation** chips, and then keep the same one for every test. Choosing it on the test chips would be cheating.

---

## 12. What we have found

> These are the results of the full **version 2** run on Kaggle: all 56 training runs finished. Every table and figure is in [`run2_results/`](../run2_results).
>
> In version 3, these models were trained again. The scores moved a little, as they do with every training: ours scored 85.5 in clear sky instead of 85.9. Optical only moved most, from 85.5 to 83.2. The main conclusions stayed the same.

### 12.1 The main scores

Water IoU (%) on the 90 test chips. The models learned from weak labels and then from hand labels (`ft`). This setting was chosen on the validation chips. Each number is the average of 3 seeds.

**Realistic clouds (the model is not told where they are):**

| Model | 0% cloud | 25% | 50% | 75% | 100% cloud |
|---|---:|---:|---:|---:|---:|
| SAR only | 67.3 | 67.3 | 67.3 | 67.3 | 67.3 |
| Optical only | 85.5 | 77.0 | 67.0 | 54.0 | 4.9 |
| Early fusion | 84.8 | 80.9 | 77.1 | 72.3 | 67.1 |
| Concatenation | **86.2** | **81.6** | 76.7 | 72.0 | 67.9 |
| Cross-attention (ours) | 85.9 | **81.6** | **77.9** | **73.5** | **68.2** |

**Clouds removed (the model is told):**

| Model | 0% cloud | 25% | 50% | 75% | 100% cloud |
|---|---:|---:|---:|---:|---:|
| SAR only | 67.3 | 67.3 | 67.3 | 67.3 | 67.3 |
| Optical only | 85.5 | 78.7 | 68.9 | 58.4 | 10.2 |
| Early fusion | 84.8 | 81.1 | 77.1 | 71.8 | 66.3 |
| Concatenation | **86.2** | **82.3** | 77.7 | 73.0 | 68.1 |
| Cross-attention (ours) | 85.9 | 82.1 | **78.3** | **74.0** | **68.2** |

Bold marks the highest number in each column. It doesn't mean that the difference is real: the three fusion models are very close to each other.

```
  Water IoU, realistic clouds    (each # is about 2.5 points)

  CLEAR SKY
    SAR only         ###########################          67.3
    Optical only     ##################################   85.5
    Cross-attention  ##################################   85.9

  50% CLOUD
    SAR only         ###########################          67.3
    Optical only     ###########################          67.0
    Cross-attention  ###############################      77.9   <-- fusion wins

  100% CLOUD
    SAR only         ###########################          67.3
    Optical only     ##                                    4.9   <-- blind
    Cross-attention  ###########################          68.2   <-- falls back on radar
```

![Water IoU against cloud cover for all five models](../run2_results/fig_cloud_curves_ft.png)

**How to read the curves:** the blue line (radar) is flat, because clouds don't affect it. The orange line (optical) starts high and falls off a cliff. The fusion lines start as high as optical and come down gently to the radar line. The bottom row scores only the pixels under the clouds.

### 12.2 See it with your own eyes

Each row is a test chip with 50% realistic cloud. **Blue** is water found correctly, **red** is water that was missed, **orange** is a false alarm, and **grey** has no label.

![Example predictions with half of the optical image under cloud](../run2_results/fig_examples.png)

Look at the **India** row. The optical-only model loses the river where the cloud is (red). Our model follows the river under the cloud, because it uses radar there. The **Pakistan** row is a hard one: radar misses most of the water, so fusion misses much of it under the cloud too.

### 12.3 Answers to our four questions

**Question 1: is cross-attention the best way to join the two satellites?**
Joining them clearly helps, but attention is **not** clearly better than simple concatenation.

| At 50% realistic cloud, our model compared with... | Difference | Likely range | Real difference? |
|---|---:|---:|---|
| SAR only | +10.5 | 5.7 to 17.5 | **Yes** |
| Optical only | +10.8 | 5.8 to 16.1 | **Yes** |
| Early fusion | +0.7 | -0.5 to 2.7 | Can't tell |
| Concatenation | +1.2 | -1.4 to 3.6 | Can't tell |

When the likely range includes 0, the difference could be luck. In clear sky our model beats SAR only by 18.6 points and ties with optical only.

**Question 2: what do clouds do?**
The optical-only model falls from 85.5 to 4.9. At about half cloud it is no better than radar. The fusion models lose accuracy slowly, and under full cloud they are as good as radar.

**Question 3: which labels teach best?**
Water IoU of our model in clear sky, first seed only:

```
    otsu    (copy the radar robot)       #######################              57.8
    agree   (where both robots agree)    ############################         70.9
    s2      (copy the optical robot)     #################################    83.5
    hand    (the teacher)                ##################################   85.8
    ft      (s2, then the teacher)       ###################################  86.7
```

- Among the weak labels, the **optical robot's are best** for our model, and the radar robot's are worst.
- "Agree" sounds safe but does badly. Our explanation is that the robots disagree on the hard pixels, so the model never practises them.
- Over 3 seeds, the 252 hand-labelled chips alone give 85.7, and thousands of `s2` chips alone give 83.2. **A few good labels beat many rough ones.** Using both gives 85.9, which is about the same as hand labels alone.

**Question 4: does it work for India?**
Our model scores **91.3** on the 14 Indian test chips, one of its better results. The Bihar maps show a believable flood season but probably miss some water ([Section 14](#14-using-it-on-a-real-monsoon-in-bihar)).

### 12.4 Which parts of the model matter?

We removed one part at a time (hand labels, one seed):

| Version of our model | Clear sky | 50% realistic cloud | 100% realistic cloud |
|---|---:|---:|---:|
| Full model | 85.8 | 77.3 | 68.9 |
| **Without cloud training** | 86.7 | **43.5** | **37.0** |
| Without terrain clues | 85.3 | 75.0 | 66.2 |
| Raw bands only, no added clues | 84.9 | 75.9 | 68.7 |
| Without the radar head | 86.0 | 78.1 | 67.7 |
| Without the reliability gate | 86.3 | 78.0 | 69.9 |

- **Practising with pretend clouds matters most by far.** Without it, the score at 50% cloud falls from 77.3 to 43.5, which is worse than using radar alone.
- **Terrain and the other added clues** seem to help a little under cloud.
- **The gate does its job, but the job turned out not to be needed.** It trusts optical 0.00 under cloud and 0.96 in clear areas, which is almost perfect. But removing it doesn't lower the score. The likely reason is that the rest of the model learns to spot clouds by itself during cloud training.

Differences of a point or two may be luck, because these tests used one seed.

**We repeated these tests in version 3.** Pretend clouds mattered most again: without them, the score at 50% cloud fell from 77.0 to 49.5. The other parts again made only small differences there. One hint appeared in both runs: on Bolivia, the place the model never saw, the added clues seem to help (82.2 with them and 73.6 without them in version 3).

### 12.5 Other useful findings

- **AI helps.** In clear sky the simple water-index rule scores 64.5 and the radar threshold rule scores 54.6. Our model scores 85.9.
- **It works in a new place.** On Bolivia, which it never saw, our model scores 82.3. SAR only scores 51.9 there.
- **Some places are harder.** In clear sky our model scores 94.5 on the Mekong chips, but 71.0 on Paraguay and 58.9 on Ghana.
- **It finds flood water, not only rivers.** In clear sky it finds 99.4% of the permanent water and 89.7% of the other water. At 50% realistic cloud it finds 99.5% and 81.8%.

---

## 13. Harder tests: real clouds, new floods and earlier methods

> These results come from **version 3** of the notebook: all 179 training runs are finished. Each score is the average of 3 seeds unless a note says otherwise. Details: [run3_results/README.md](../run3_results/README.md).

Section 12 left three questions open:

| # | Question | Why it matters |
|---|---|---|
| 5 | Does the model work under **real** clouds, on floods it has never seen? | Pretend clouds are only practice |
| 6 | Does it work in **India** if it has never seen an Indian image? | That's what happens when a new flood comes |
| 7 | Is it better than **earlier methods** when everybody gets the same data? | Without a fair race, "ours is better" means little |

### 13.1 The idea: practise with real clouds

**Simple idea:** you can practise driving in a simulator, but one day you have to practise in real rain. Our pretend clouds were the simulator. Now we also train with real clouds from the second dataset ([Section 4.6](#46-a-second-dataset-with-real-clouds-c2s-ms-floods)).

```
   One training batch

   |============ half ============|============ half ============|
     hand-labelled chips            chips with REAL clouds
     (clear, some with              (water under the cloud is
     pretend clouds)                known from the radar image)
```

**How do we know that the clouds help, and not just the extra pictures?** We train a twin model, called the **control**. It sees the same extra pictures, but the cloudy areas are left out of its lessons.

```
   Model A  (before)        hand labels only
   Model B  (control)       hand labels + extra floods, cloudy areas left out
   Model C  (real clouds)   hand labels + extra floods, cloudy areas included

   B - A  =  help from the extra floods and their radar-based labels
   C - B  =  help from the real clouds themselves
```

### 13.2 Question 5: seven new floods

We tested on 455 chips from 7 floods that no model saw in training. Water IoU (%):

| Model | Whole image | Only under real cloud |
|---|---:|---:|
| A. Ours, hand labels only | 81.8 | 68.1 |
| B. Ours, control | 87.5 | 82.3 |
| **C. Ours, with real clouds** | **88.7** | **85.6** |
| Concatenation, with real clouds | 88.7 | 85.5 |
| SMAGNet, with real clouds | 87.6 | 86.2 |
| Radar only, with real clouds | 85.0 | 84.4 |
| Simple radar threshold (Otsu) | 39.9 | 59.3 |

```
  Under real cloud    (each # is about 2.5 points)

    A. hand labels only   ###########################          68.1
    B. control            #################################    82.3   +14.2 from extra floods
    C. with real clouds   ##################################   85.6   + 3.3 from the clouds
```

**What this says**

- **The new training helps a lot:** +17.5 points under real cloud (likely range 11.5 to 24.7).
- **Most of the gain comes from seeing more floods,** with labels drawn on radar images. The real clouds add 3.3 points (likely range 1.6 to 5.4). That is a small but real gain.
- **The network design hardly matters here.** Ours, concatenation and SMAGNet are about level.
- **Under the cloud itself, fusion isn't clearly better than radar only** (+1.2). Over the whole image it is (+3.7).
- It doesn't help everywhere. Six of the seven floods have some water under cloud, and most of that water is in a single Australian flood. Learning under real clouds helped in five of the six and hurt in one (Congo, 64.8 against 81.0).

### 13.3 Question 6: India, with no Indian image in training

All 68 chips show the Assam flood of 12 August 2016. We compare with simple rules used in Indian flood studies. The strongest one is written after the method of NRSC/ISRO: find dark radar areas in each tile, then remove places that are too high above the nearest river.

| Model | Real monsoon clouds, whole image | Only under real cloud | Clear sky |
|---|---:|---:|---:|
| Ours, no real clouds in training | 51.1 | 36.4 | **78.8** |
| Ours, control | 56.5 | 44.0 | 71.7 |
| **Ours, with real clouds** | **57.6** | **49.1** | 70.2 |
| Concatenation, with real clouds | 55.5 | 47.9 | 71.4 |
| SMAGNet, with real clouds | 52.7 | 46.6 | 63.4 |
| NRSC/ISRO-style rule | 48.0 | 48.0 | 54.2 |
| Otsu rule on VV (IIT Roorkee style) | 46.1 | 44.1 | 51.6 |

(The clear-sky column uses labels drawn by hand on clear images, and the other two use labels drawn on radar. Don't compare numbers across them.)

- **Over the whole image we beat the NRSC/ISRO-style rule** by 9.6 points (likely range 3.3 to 16.1).
- **Under the clouds alone we only match it:** 49.1 against 48.0.
- **There is a price:** in clear sky, the model trained with real clouds seems to score lower than before (70.2 against 78.8). Most of that drop also appears in the control.
- **Two honest warnings.** This is one flood only. And we had the idea of real-cloud training *after* seeing a weak first result on these chips, so this is not a surprise test. The seven new floods in 13.2 are the fair one.

These scores are much lower than the 91.3 in [Section 12.3](#123-answers-to-our-four-questions). There, Indian chips were part of the training and only 14 easier chips were tested.

### 13.4 Question 7: a fair race against earlier methods

**Simple idea:** you can't say who runs faster if one runner starts closer to the finish. Published scores come from different inputs, labels and training. So we rebuilt the earlier methods in our notebook and gave them the same 252 hand-labelled chips, the same clouds and the same scoring.

| Method | What it is | What it sees |
|---|---|---|
| **SMAGNet** (2026) | The closest earlier idea: joins radar and optical with gates, for missing optical data | Radar + 4 optical bands |
| **SMAGNet, our inputs** | The same network, with everything our model gets | Radar + optical + terrain |
| **SegFormer-B2** | A strong modern image network | Optical |
| **Prithvi-EO-2.0** | A large model from IBM and NASA, pre-trained on satellite images | Optical |
| **FCN** | The older kind of network used in the dataset's first paper | Radar |

Water IoU (%) on the 90 test chips:

| Model | Clear | 50% realistic cloud | 100% realistic cloud |
|---|---:|---:|---:|
| **Cross-attention (ours)** | 85.6 | **77.1** | **69.2** |
| Concatenation (ours) | 85.3 | 76.1 | 67.8 |
| SMAGNet, our inputs | 83.2 | 74.7 | 68.4 |
| SMAGNet, published inputs | 79.8 | 71.2 | 65.4 |
| SegFormer-B2 | 83.2 | 64.4 | 0.0 |
| Prithvi-EO-2.0 | 78.7 | 67.1 | 3.7 |
| FCN (radar) | 67.4 | 67.4 | 67.4 |
| Optical U-Net trained only on clear images | **86.2** | | |

**Who wins?**

```
   HALF CLOUDY    ours beats SegFormer, Prithvi, FCN and SMAGNet as published   -> clear win
                  ours against SMAGNet with our inputs: +2.4                    -> can't tell

   CLEAR SKY      ours against an optical U-Net: -0.6                           -> about level
```

- **Fusion is for cloudy days.** In clear sky, a plain optical U-Net is as good as ours or slightly better.
- **SMAGNet with equal inputs is not clearly behind us.** Much of the gap to the published version comes from what the network sees, not from how it is built.
- **We can't claim to beat Prithvi in clear sky.** When trained on clear images only, our copy scores 79.9 (1 seed), below its published 82 to 83. Our copy is probably not as good as the authors' own.

### 13.5 Other ideas we tried

| Idea | Simple meaning | Result |
|---|---|---|
| **Self-training** | Our own model labels the 4,160 weak chips again, and a new model learns from those labels | +1.2 to +2.2 points. Could be luck |
| **Before-flood radar and water history** | Show the model what the place looked like before | No clear gain for our fusion model |
| **SMAGNet's home ground** | Train and test on the second dataset | Ours 81.2, SMAGNet 80.0. Not a clear difference |
| **Self-training, tested on the 7 new floods** | The same idea, without real clouds in training | Whole image: SMAGNet 83.6, ours 81.1. **Here SMAGNet is better** |

### 13.6 What we can and can't say

| Claim | Can we say it? |
|---|---|
| Using both satellites beats using either one alone under partial cloud | **Yes** |
| Training on more floods, with their real clouds, makes the model much better on new floods | **Yes** |
| It beats the NRSC/ISRO-style rule on an Indian flood it never saw | **Yes, over the whole image, for one flood** |
| It beats SegFormer and Prithvi under cloud | **Yes** |
| Our network design is better than concatenation or SMAGNet | **No.** The winner changes with the test |
| Self-training or before-flood radar helps | **Not shown** |
| Our model is the best in clear sky | **No** |
| Joining radar and optical with gates is a new idea | **No.** SMAGNet did it first |

**So the main lesson of the project is about training, not about the network:** show the model many floods and many clouds, and it copes better with new ones.

The full reasoning and the published scores are in [COMPARISON_PLAN.md](COMPARISON_PLAN.md).

---

## 14. Using it on a real monsoon in Bihar

**Simple idea:** take a picture of the same place every 12 days or so during the rainy season. For each spot, count how often it was under water.

```
  Same spot, 10 dates (W = water, . = dry)

   Jun  Jun  Jul  Jul  Aug  Aug  Sep  Sep  Oct  Oct
    .    .    W    W    W    W    W    .    .    .      5 of 10 = 0.5
                                                         "flooded half the time"

    W    W    W    W    W    W    W    W    W    W      10 of 10 = 1.0
                                                         "a river or lake"
```

This number is called the **hydroperiod**: the share of observed dates on which a spot is water.

**The steps**

```
  Sentinel-1 radar images, June to October 2021
  A 15 km x 15 km area in the Kosi / Darbhanga plains
            |
            v
  Clean them so they look like the training images
  (convert to dB, remove noise, fix a position error of about 55 m)
            |
            v
  Run our trained model on every date, using RADAR ONLY
            |
            v
  Count the water dates for each pixel  --->  HYDROPERIOD MAP
            |
            v
  Take away permanent water (JRC map)   --->  SEASONAL FLOODING MAP
```

**Why radar only here?** In version 1 we used optical images on dates when they were clear. The mapped water area then jumped with the *weather*. On 7 September 2021, the same model mapped 187 km² with optical and 125 km² without it. Using the same input on every date makes the dates comparable. For dates with a clear optical image, the notebook also makes a map with both satellites, as a cross-check.

**Which model makes these maps?** The final version 3 model with the best score on the validation chips. It learned with self-training, and it also gets a radar image from before the flood and the water history of the place. It was not trained with real clouds.

**What we found.** The area is about 236 km²:

```
  Water area from radar, km2
   3 Jun    21  ####
  15 Jun    25  #####
  27 Jun    54  ###########
   9 Jul   162  ################################
  21 Jul   166  #################################
   2 Aug   158  ################################
  14 Aug   141  ############################
  26 Aug   155  ###############################
   7 Sep   141  ############################
  19 Sep   100  ####################
   1 Oct    56  ###########
  13 Oct    58  ############
  25 Oct   104  #####################
```

![Radar image, hydroperiod map and seasonal flooding map for Bihar](../run3_results/final/fig_hydroperiod.png)

In the maps, darker blue means that the spot was under water on more dates.

- **The season has a clear shape.** Water rises sharply in early July, peaks on 21 July at 166 km² (about 70% of the area), stays high through August, and drains in September.
- **It rises again in late October.** On that date the maps that use the optical image also show more water than on 1 October, so it's not only a radar effect. We haven't checked the cause.

**Does radar miss water here? Probably, yes.** On the 7 dates with a usable optical image, we compared three ways of mapping the same clear ground:

```
  Total water area found, compared with the simple water index (= 100)

    Simple water index (MNDWI > 0)   ########################################  100
    Our model, both satellites       ##############################            76
    Our model, radar only            #######################                   57
```

The simple index tends to mark too much, such as wet soil, so the true gap is smaller than it looks. Still, the Bihar flood areas are best read as **low estimates**.

We have **no hand labels in Bihar**, so this shows how the model can be used. It doesn't prove how accurate it is there.

---

## 15. How we get insights from the data

Each question from Section 1 follows the same path from raw data to an answer:

```
   raw images --> clues --> model --> water map --> compare or count --> insight
```

| Question | What we compare | What it can tell us |
|---|---|---|
| **1. Which way of joining is best?** | IoU of all five models on the same chips, with bootstrap | Whether attention is worth the extra complexity |
| **2. What do clouds do?** | IoU at 0, 25, 50, 75 and 100% cloud | When radar takes over from optical, and how much fusion saves |
| **3. Which labels are best?** | Same model, five label settings, always tested on hand labels | Whether to spend effort on more labels or on better ones |
| **4. How long was the land flooded?** | Count of water dates per pixel in Bihar | Where water stays longest, and when it rises and drains |
| **5. Does it work on new floods with real clouds?** | IoU under real cloud on 7 new floods, against a control | Whether the clouds help, or only the extra pictures |
| **6. Does it work in a new Indian flood?** | IoU on 68 Indian chips, against the rules used in Indian studies | Whether AI is worth it for India |
| **7. Is it better than earlier methods?** | All methods rebuilt and trained on the same chips | Whether the design matters, or the data |
| **Which part of the model helps?** | Full model against the model with one part removed | What to keep, and what to drop |
| **Does it find flood water, or only rivers?** | Recall on permanent water and on other water, separately | Whether it is useful for floods. (In clear sky: 99.4% and 89.7%) |

**An example of turning a number into an insight**

```
  NUMBER    At 50% realistic cloud: SAR only 67.3, optical only 67.0, ours 77.9
               |
  CHECK     Bootstrap: ours beats SAR only by 10.5 points
            (likely range 5.7 to 17.5, which does not include 0)
               |
  MEANING   The difference is larger than the luck of which chips we tested
               |
  INSIGHT   On a half-cloudy day, don't throw away either image. Use both.
```

---

## 16. Limitations

What the project can't do or can't prove, stated openly:

**About the data**

| Limitation | Why it matters |
|---|---|
| Pretend clouds are not real clouds | Real thin cloud and haze are more varied than ours. That's why we also test on real clouds |
| The water labels in the real-cloud dataset were drawn on radar images | They favour models that use radar |
| All Indian hand labels come from one flood (Assam, August 2016) | We can't be sure that the result holds for other Indian floods |
| Hand labels were drawn only where the optical image was clear | Clear-sky scores favour models that use optical images |
| The test set is small: 90 chips, 14 from India and 15 from Bolivia | One unusual chip can move a score, so look at the ranges and not only the averages |
| Weak labels contain mistakes | The model can learn those mistakes |
| The height map was edited over known water | It may give the model a hint about permanent water. We test this by removing the terrain clues |

**About what satellites can see**

| Limitation | Why it matters |
|---|---|
| Wind makes water rough, so it looks bright to radar | Some water is missed |
| Smooth surfaces and radar shadow look dark | Some dry land is called water |
| Water under thick plants, such as mangroves, is mostly hidden | It is missed by both satellites |
| Flooded paddy fields look like floods | The model can't tell a farmer's water from flood water |
| The satellite passes only every several days | Short floods between two passes are missed |

**About the method**

| Limitation | Why it matters |
|---|---|
| Cross-attention did not clearly beat concatenation | We can't claim that attention is better, only that fusion is |
| SMAGNet with the same inputs or the same training is about as good | Gated fusion is not our invention, and we can't claim a better design |
| In clear sky, a plain optical U-Net is as good or slightly better | Our model is worth using when there are clouds |
| Our copy of Prithvi scores below its published result | We can't claim to beat Prithvi in clear sky |
| Real-cloud training lowered the clear-sky score in India | Better under cloud can mean worse in clear sky |
| The real-cloud idea came after a weak first result in India | The India real-cloud test is not a surprise test. The 7 new floods are |
| Removing the gate didn't lower the score | We can't claim that the gate improves accuracy, only that it finds clouds |
| Under full cloud we are only as good as radar | Fusion can't bring back information that isn't there |
| The ablations and the `otsu` and `agree` settings use one seed | Small differences there may be luck |
| Radar alone probably misses water in Bihar | The flooded areas and durations there are likely too low |
| No ground truth in Bihar | The Bihar maps are a demonstration, not a measured result |
| The permanent-water map marks very little of the Bihar area | So "seasonal flooding" there still includes some river channels |

**What could come next:** label 25 to 30 chips from a second Indian flood by hand (such as Bihar 2021), and compare the Bihar maps with official flood outlines from Copernicus EMS.

---

## 17. Small dictionary

| Word | Simple meaning |
|---|---|
| **Ablation** | Removing one part to see whether it mattered |
| **Backscatter** | The part of the radar ping that comes back |
| **Band** | One "colour" layer of an image |
| **Batch** | The pictures the model looks at before one adjustment |
| **Bootstrap** | Re-drawing the test chips many times to see how much is luck |
| **Chip** | One square picture, 512 x 512 pixels |
| **Cross-attention** | Two images asking each other for useful information |
| **Control** | A twin model that is the same except for one thing, to see what that thing does |
| **dB (decibel)** | The unit for echo strength. Lower means darker |
| **Encoder / decoder** | The part that understands / the part that draws |
| **Feature** | A clue made from the raw data |
| **Fine-tuning** | Extra training on a small set of better answers |
| **Fusion** | Joining information from two sources |
| **Gate** | The part that decides how much to trust the optical image |
| **Ground truth** | The correct answer |
| **Hydroperiod** | The share of dates on which a spot is under water |
| **IoU** | The overlap between the model's map and the true map |
| **Label** | The answer for each pixel |
| **Loss** | A number for how wrong the model is |
| **NDWI / MNDWI** | Water indices: clues that are high for water |
| **Optical** | An image made with light, like a photo |
| **Otsu** | A simple rule that picks the best cut-off between dark and bright pixels |
| **SAR** | Synthetic aperture radar, the kind of radar on Sentinel-1 |
| **Self-training** | A model learns from labels made by an earlier version of itself |
| **Seed** | The random starting point of a training run |
| **Segmentation** | Giving every pixel a label |
| **Speckle** | The graininess of radar images |
| **Threshold** | The cut-off between "yes" and "no" |
| **U-Net** | A model that shrinks the picture to understand it, then grows it back to draw a map |
| **Weak label** | An answer made by a rule, which can be wrong |

---

## Sources

- **Sen1Floods11:** Bonafilia et al., *Sen1Floods11: a georeferenced dataset to train and test deep learning flood algorithms for Sentinel-1*, CVPR Workshops 2020. [Data and code](https://github.com/cloudtostreet/Sen1Floods11)
- **Sentinel-1 and Sentinel-2:** European Union Copernicus programme
- **C2S-MS Floods:** Cloud to Street and Microsoft, CC BY 4.0. [AWS Open Data](https://registry.opendata.aws/c2smsfloods/)
- **Earlier methods:** full list with links in [COMPARISON_PLAN.md](COMPARISON_PLAN.md#references)
- **Elevation:** Copernicus DEM GLO-30
- **Permanent water:** JRC Global Surface Water, Pekel et al., *Nature* 2016
- **Code:** [`monsoon_flood_mapping.ipynb`](../monsoon_flood_mapping.ipynb)

The sample numbers and pictures in Sections 4 to 7 were made from the real dataset files with the notebook's own functions.
