import cv2
import os,numpy

alg = "haarcascade_frontalface_default.xml"
dataset = "Datasets"

print("Training.....")
(images,labels,names,id) = ([],[],{},0)
for (subdirs,dirs,files) in os.walk(dataset):
    for subdir in dirs :
        names[id] = subdir
        subjectPath = os.path.join(dataset,subdir)
        for filename in os.listdir(subjectPath) :
            path = subjectPath+'/'+filename
            label = id
            images.append(cv2.imread(path,0))
            labels.append(int(label))
        id+=1

width,height = 130,100

(images,labels) = [numpy.array(lst) for lst in [images,labels]]

model = cv2.face.FisherFaceRecognizer_create()
model.train(images,labels)


haar = cv2.CascadeClassifier(alg)

cam = cv2.VideoCapture(0)

cnts = 1
while True :
    _,img = cam.read()
    gray = cv2.cvtColor(img,cv2.COLOR_BGR2GRAY)
    faces = haar.detectMultiScale(gray,1.3,5)

    for (x,y,w,h) in faces :
        cv2.rectangle(img,(x,y),(x+w,y+h),(0,255,0),2)
        face = gray[y:y+h,x:x+w]
        face_res = cv2.resize(face,(width,height))

        prediction = model.predict(face_res)
        cv2.rectangle(img,(x,y),(x+w,y+h),(0,155,200),2)

        if prediction[1] < 800 :
            
            cv2.putText(img,"%s - %f"%(names[prediction[0]],prediction[1]),(x-10,y-10),cv2.FONT_HERSHEY_SIMPLEX,1,(0,0,255),2)

        else :
            cnts += 1
            cv2.putText(img,"unknown person",(x-10,y-10),cv2.FONT_HERSHEY_SIMPLEX,1,(0,0,255),2)

            if cnts >= 100 :
                cv2.imwrite("unknown Person.png",img)
                cnts = 0
    cv2.imshow("Open cv",img)

    key = cv2.waitKey(10)
    if key ==  27 :
        break

cam.release()
cv2.destroyAllWindows()
