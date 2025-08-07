import cv2
import os
alg = "haarcascade_frontalface_default.xml"
dataset = "Datasets"
sub_data = "Virat"

path = os.path.join(dataset,sub_data)

width,height = 130,100
if not os.path.isdir(path) :
    os.mkdir(path)

face_cascade = cv2.CascadeClassifier(alg)
cam = cv2.VideoCapture(0)
count = 1
while count<=50 :
    print(count)
    _,img = cam.read()
    gray = cv2.cvtColor(img,cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray,1.3,6)
    for (x,y,w,h) in faces :
        cv2.rectangle(img,(x,y),(x+w,y+h),(0,255,0),1)
        face = gray[y:y+h,x:x+w]
        face_resize = cv2.resize(face,(width,height))
        cv2.imwrite("%s/%s.png"%(path,count),face_resize)

    count+=1

    cv2.imshow("Open cv",img)
    key = cv2.waitKey(10)
    if key == 27 :
        break
cam.release()
cv2.destroyAllWindows()
    
