import cv2
from cv2 import FILLED
import mediapipe as mp
import math
import numpy as np
from ctypes import cast, POINTER
from comtypes import CLSCTX_ALL
from pycaw.pycaw import AudioUtilities, IAudioEndpointVolume

devices = AudioUtilities.GetSpeakers()
interface = devices.Activate(IAudioEndpointVolume._iid_, CLSCTX_ALL, None)
volume = cast(interface, POINTER(IAudioEndpointVolume))

mp_drawing = mp.solutions.drawing_utils
mp_hands = mp.solutions.hands
hands = mp_hands.Hands()

cap = cv2.VideoCapture(0)

while True:
    success, image = cap.read()
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    results = hands.process(image)

    if  results.multi_hand_landmarks:
        for HandLms in results.multi_hand_landmarks:
            lmList = []
            for id, lm in enumerate(HandLms.landmark):
                h, w, c = image.shape
                cx, cy = int(lm.x*w), int(lm.y*h)
                
                lmList.append([id,cx,cy])
                
            if lmList:
                x1,y1 = lmList[4][1],lmList[4][2]
                x2,y2 = lmList[8][1],lmList[8][2]

                cv2.circle(image,(x1,y1), 10,(0,100,0),cv2.FILLED)
                cv2.circle(image,(x2,y2), 10,(0,100,0),cv2.FILLED)
                cv2.line(image,(x1,y1),(x2,y2),(25,80,150),5)

                length = math.hypot(x2-x1,y2-y1)
                
                if length<25:
                    z1 = (x1 + x2)//2
                    z2 = (y1 + y2)//2

                    cv2.circle(image,(z1,z2), 20,(0,0,100),cv2.FILLED)
            
            volrange = volume.GetVolumeRange()
            minvol = volrange[0]
            maxvol = volrange[1]
            vol = np.interp(length, [10,280], [minvol,maxvol])
            volbar = np.interp(length, [10,280], [400,150])
            volpercentage = np.interp(length, [10,280], [0,100])
            volume.SetMasterVolumeLevel(vol, None)

            cv2.rectangle(image, (50,150), (85,400), (0,0,0), 2)
            cv2.rectangle(image, (50,int(volbar)), (85,400), (0,100,0), cv2.FILLED)
            cv2.putText(image, str(int(volpercentage)), (40,450), cv2.FONT_HERSHEY_PLAIN, 3, (255,255,255), 2)

            #mp_drawing.draw_landmarks(image, HandLms, mp_hands.HAND_CONNECTIONS)

    cv2.imshow("WIRELESS SOUND CONTROLLER", image)
    cv2.waitKey(1)

from keras import models
from keras import layers
from keras import optimizers
from keras.preprocessing.image import ImageDataGenerator

Imagesize=128
model = models.Sequential()
model.add(layers.Conv2D(32, (3, 3), activation='relu', input_shape=(Imagesize,Imagesize,3)))
model.add(layers.MaxPooling2D((2, 2)))
model.add(layers.Conv2D(64, (3, 3), activation='relu'))
model.add(layers.MaxPooling2D(2, 2))
model.add(layers.Conv2D(128, (3, 3), activation='relu'))
model.add(layers.MaxPooling2D(2, 2))
model.add(layers.Conv2D(256, (3, 3), activation='relu'))
model.add(layers.MaxPooling2D(2, 2))
model.add(layers.Flatten())
model.add(layers.Dropout(0.25))
model.add(layers.Dense(512, activation='relu'))
model.add(layers.Dense(3, activation='softmax'))

model.compile(loss='categorical_crossentropy', optimizer='adam', metrics=['accuracy'])
data_train = ImageDataGenerator(rescale=1./255,rotation_range=40,horizontal_flip=True)
data_valid = ImageDataGenerator(rescale=1.255)
train_gen = data_train.flow_from_directory('data/train',target_size=(Imagesize,Imagesize),batch_size=108, class_mode='categorical')
valid_gen = data_valid.flow_from_directory('data/valid', target_size=(Imagesize,Imagesize), batch_size=108, class_mode='categorical')
model.fit_generator(train_gen, epochs=10, steps_per_epoch=47, validation_data=valid_gen, validation_steps=7, workers=4)