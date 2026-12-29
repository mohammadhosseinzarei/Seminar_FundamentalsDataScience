# # درخت تصمیم

import numpy as np
import pandas as pd

data = pd.DataFrame({
    "Age": ["Young", "Young", "Young",
            "Middle", "Middle", "Middle",
            "Old", "Old", "Old", "Old"],

    "Income": ["Low", "High", "High",
               "High", "Low", "High",
               "Low", "High", "High", "Low"],

    "Buy": ["No", "No", "Yes",
            "Yes", "Yes", "Yes",
            "No", "No", "No", "Yes"]
})

print(data)


# Probability
def p_k(f1, l1, f2, l2, l3):
    return (
        np.count_nonzero(
            (data[f1] == l1) & (data[f2] == l2)
        )
        /
        np.count_nonzero(
            ((data[f1] == l1) & (data[f2] == l2)) |
            ((data[f1] == l1) & (data[f2] == l3))
        )
    )


# Entropy of a branch
def Ent(f1, l1, f2, l2, l3):
    x = [l2, l3]

    return -sum(
        p_k(f1, l1, f2, x[i], x[1-i]) *
        np.log2(
            p_k(f1, l1, f2, x[i], x[1-i])
        )
        for i in range(len(x))
        if p_k(f1, l1, f2, x[i], x[1-i]) != 0
    )


# Weight of a branch
def D(f1, l1, f2, l2, l3):
    return (
        np.count_nonzero(
            ((data[f1] == l1) & (data[f2] == l2)) |
            ((data[f1] == l1) & (data[f2] == l3))
        )
        / len(data)
    )


# Entropy of the whole dataset
def Ent_total(f):
    values = data[f].unique()

    return -sum(
        (np.count_nonzero(data[f] == x) / len(data)) *
        np.log2(np.count_nonzero(data[f] == x) / len(data))
        for x in values
    )


# Information Gain
def Gain(f1, f2, l2, l3):

    values = data[f1].unique()

    weighted_entropy = 0

    for value in values:
        weighted_entropy += (
            D(f1, value, f2, l2, l3)
            *
            Ent(f1, value, f2, l2, l3)
        )

    return Ent_total(f2) - weighted_entropy
print("\nTotal Entropy:")
print(Ent_total("Buy"))

print("\nEntropy Young:")
print(Ent("Age", "Young", "Buy", "Yes", "No"))

print("\nEntropy Middle:")
print(Ent("Age", "Middle", "Buy", "Yes", "No"))

print("\nEntropy Old:")
print(Ent("Age", "Old", "Buy", "Yes", "No"))

print("\nWeight Young:")
print(D("Age", "Young", "Buy", "Yes", "No"))

print("\nWeight Middle:")
print(D("Age", "Middle", "Buy", "Yes", "No"))

print("\nWeight Old:")
print(D("Age", "Old", "Buy", "Yes", "No"))

print(f"Information Gain of Age:")
print(Gain("Age", "Buy", "Yes", "No"))

print(f"Information Gain of Income:")
print(Gain("Income", "Buy", "Yes", "No"))

import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from sklearn import datasets
iris=datasets.load_iris()
X=iris.data
y=iris.target
from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test=train_test_split(X,y, test_size=0.25, random_state=42)
from sklearn.tree import DecisionTreeClassifier
classifier=DecisionTreeClassifier()
classifier.fit(X_train, y_train)
y_pred=classifier.predict(X_test)
from sklearn.metrics import classification_report, confusion_matrix
print(confusion_matrix(y_test, y_pred))
print(classification_report(y_test, y_pred))

# # بیز ساده

import numpy as np 
import matplotlib.pyplot as plt
import pandas as pd

df=pd.read_csv("watermelon.csv")
cont_rT=np.count_nonzero(df['ripe']==True)/len(df['ripe'])
cont_rf=np.count_nonzero(df['ripe']==False)/len(df['ripe'])
#print(f"p(ripe=True)= {np.round(cont_rT,3)}\np(ripe=false)= {np.round(cont_rf,3)}")
def p_xy(df, p_x, p_y, valx, valy):
    for x in df[:0]:
        if x ==p_x:
            return np.round(np.count_nonzero((df[p_x] == valx) & (df[p_y]==valy))/np.count_nonzero(df[p_y]==valy),3)
def p_cont(df, p_x, p_y, valx, valy):
    data = df[df[p_y]==valy][p_x]
    mean, std = data.mean(), data.std()
    return np.exp(-(valx-mean)**2/(2*std**2))/(np.sqrt(2*np.pi)*std)

p_true = (cont_rT
            * p_xy(df, 'color',   'ripe', 'green',   True)
            * p_xy(df, 'root',    'ripe', 'curly',   True)
            * p_xy(df, 'sound',   'ripe', 'muffled', True)
            * p_xy(df, 'texture', 'ripe', 'clear',   True)
            * p_xy(df, 'umbilicus',   'ripe', 'hollow',  True)
            * p_xy(df, 'surface',   'ripe', 'hard',    True)
            * p_cont(df, 'density', 'ripe', 0.697, True)
            * p_cont(df, 'sugar',   'ripe', 0.460, True))
p_false = (cont_rf
            * p_xy(df, 'color',   'ripe', 'green',   False)
            * p_xy(df, 'root',    'ripe', 'curly',   False)
            * p_xy(df, 'sound',   'ripe', 'muffled', False)
            * p_xy(df, 'texture', 'ripe', 'clear',   False)
            * p_xy(df, 'umbilicus',   'ripe', 'hollow',  False)
            * p_xy(df, 'surface',   'ripe', 'hard',    False)
            * p_cont(df, 'density', 'ripe', 0.697, False)
            * p_cont(df, 'sugar',   'ripe', 0.460, False))
print(f"P(ripe=True)  ≈ {p_true:.3f}")
print(f"P(ripe=False) ≈ {p_false:.2e}")
print("ripe =", p_true > p_false)

# وارد کردن کتابخانه‌ها
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

# وارد کردن مجموعه داده
url = "https://archive.ics.uci.edu/ml/machine-learning-databases/iris/iris.data"

# Assign colum names to the dataset
names = ['sepal-length', 'sepal-width', 'petal-length', 'petal-width', 'Class']

# Read dataset to pandas dataframe
dataset = pd.read_csv(url, names=names)

# پیش‌پردازش
X = dataset.iloc[:, :-1].values
y = dataset.iloc[:, 4].values

# تقسیم مجموعه داده
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42)

# مقیاس‌بندی ویژگی‌ها
from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()
scaler.fit(X_train)

X_train = scaler.transform(X_train)
X_test = scaler.transform(X_test)
from sklearn.naive_bayes import GaussianNB
classifier=GaussianNB()
fit=classifier.fit(X_train, y_train)
y_pred = classifier.predict(X_test)
from sklearn.metrics import classification_report, confusion_matrix
print(confusion_matrix(y_test, y_pred))
print(classification_report(y_test, y_pred))

# # رگرسیون خطی

import numpy as np
from sklearn.linear_model import LinearRegression
import matplotlib.pyplot as plt

x=np.array([1, 2, 3, 4, 5])
y=np.array([1, 2, 1.3, 3.75, 2.25])
def mean(x, y):
    xbar=sum(x)/len(x)
    ybar=sum(y)/len(y)
    return xbar, ybar
def var(x):
    xbar, ybar=mean(x, y)
    res=[(x-xbar)**2 for x in x]
    return sum(res)/(len(res)-1)

def cov(x, y):
     xbar, ybar=mean(x, y)
     res_x=[(x-xbar) for x in x]
     res_y=[(y-ybar) for y in y]
     res=[(res_x[i]*res_y[i]) for i in range(len(res_x))]
     return sum(res)/(len(res)-1)
def parhat(x, y):
    xbar, ybar=mean(x, y)
    beta_hat=cov(x,y)/var(x)
    alpha_hat=ybar - beta_hat*xbar
    return beta_hat, alpha_hat
x_bar, y_bar=mean(x, y)
print(f"x bar ={x_bar:.2f}\ny bar= {y_bar:.2f}\nvar x = {var(x):.2f}\ncor = {cov(x,y):.2f}\nalpha_hat = {parhat(x, y)[1]:.2f}\nbeta_hat = {parhat(x, y)[0]}")
print(f'y_hat= {parhat(x, y)[1]:.2f} - {parhat(x, y)[0]}*x')

x=[[1.0], [2.0], [3.0], [4.0], [5.0]]
y=[1.00, 2.00, 1.30, 3.75, 2.25]
print(np.shape(x))
lr=LinearRegression()
fit=lr.fit(x, y)
print(f"beta hat= {fit.coef_[0]:2f}\nalaphahat = {fit.intercept_:.2f}")
beta_hat=fit.coef_[0]
alpha_hat=fit.intercept_
yhat=[(alpha_hat + beta_hat*x[i][0]) for i in  range(len(x))]
print(yhat)
plt.plot(x, y)
plt.plot(x, yhat)
plt.legend(["model real", "model pridection"])
plt.show()

# # رگرسیون  چند جمله ای برای برای مثال از درجه دو 

import numpy as np
import matplotlib.pyplot as plt
def esti_B(X, y):
    return np.linalg.inv(np.matrix(X.T@X))@X.T@y
X=np.array([[1, 3, 9], [1, 4, 16], [1, 5, 25], [1, 6, 36], [1, 7, 49]])
y=np.array([[2.5], [3.2], [3.8],[6.5], [11.5]])
B=np.array(esti_B(X, y))
beta0=np.round(B[0][0],2)
beta1=np.round(B[1:][0][0], 2)
beta2=np.round(B[1:][1][0],2)
print(f"coef= {B[1:]}\nintercept= {B[0]}")
print(f'beta0 = {beta0}\nbeta1 = {beta1}\nbeta2 = {beta2}')
print(f'model pridection={beta0} + ({beta1})*x_1 + {beta2}*x_2  ')

import matplotlib.pyplot as plt
X=[[3], [4], [5], [6], [7]]
Y=[2.5, 3.2, 3.8, 6.5, 11.5]
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures
poly_reg=PolynomialFeatures(degree=2)
X_poly=poly_reg.fit_transform(X)
lin_reg2=LinearRegression()
fit=lin_reg2.fit(X_poly, Y)
print(f"intercept= {fit.intercept_}\ncoef= {fit.coef_}")
X1=[3, 4, 5, 6, 7]
X2=[9, 16, 25, 36, 49]
pridy=fit.intercept_+[fit.coef_[1]*X1[i] for i in range(len(X1))]+[fit.coef_[2]*X2[i] for i in range(len(X2))]
print(pridy)
plt.plot(X, Y)
plt.plot(X, pridy)
plt.legend(["model real", "modle pridection"])
plt.show()

import matplotlib.pyplot as plt
x=[[1.0], [2.0], [3.0], [4.0], [5.0]]
y=[1.00, 2.00, 1.30, 3.75, 2.25]
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures
poly_reg=PolynomialFeatures(degree=2)
X_poly=poly_reg.fit_transform(X)
lin_reg2=LinearRegression()
fit=lin_reg2.fit(X_poly, Y)
print(f"intercept= {fit.intercept_}\ncoef= {fit.coef_}")
X1=[1, 2, 3, 4, 5]
X2=[1, 4, 9, 16, 25]
pridy=fit.intercept_+[fit.coef_[1]*X1[i] for i in range(len(X1))]+[fit.coef_[2]*X2[i] for i in range(len(X2))]
print(pridy)
plt.plot(X, Y)
plt.plot(X, pridy)
plt.legend(["model real", "modle pridection"])
plt.show()

# # رگرسیون خطی چندگانه

import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression

def esti_B(X, y):
    return np.linalg.inv(np.matrix(X.T@X))@X.T@y

X=np.array([[1, 1, 1], [1, 1, 2], [1, 2, 2], [1, 0, 1]])
y=np.array([[3.25], [6.5], [3.5], [5.0]])
B=np.array(esti_B(X, y))
beta0=np.round(B[0][0],2)
beta1=np.round(B[1:][0][0], 2)
beta2=np.round(B[1:][1][0],2)
print(f"coef= {B[1:]}\nintercept= {B[0]}")
print(f'beta0 = {beta0}\nbeta1 = {beta1}\nbeta2 = {beta2}')
print(f'model pridection={beta0} + ({beta1})*x_1 + {beta2}*x_2 ')

X=[[1,1], [1, 2], [2, 2], [0, 1]]
Y=[3.25, 6.5, 3.5, 5.0]
lr=LinearRegression()
fit=lr.fit(X, Y)
print(f"coef= {fit.coef_}\nintercept= {fit.intercept_}")
x1=[X[i][0] for i in range(len(X))]
x2=[X[i][1] for i in range(len(X))]
yhat=fit.intercept_ + [fit.coef_[0]*x1[i] for i in range(len(x1))] + [fit.coef_[1]*x2[i] for i in range(len(x2))]
print(f"X1= {x1}\nx2={x2}")
fig = plt.figure(figsize=(12, 8))
ax = plt.axes(projection="3d")
ax.scatter3D(x1, x2, y,  cmap='cividis');
ax.plot3D(x1, x2, Y, 'green')
ax.plot3D(x1, x2, yhat, 'red')
ax.set_xlabel("X1")
ax.set_ylabel("X2")
ax.set_zlabel("Y")
plt.show()

# # رگرسیون لجستیک در یادگیری ماشین
#
# رگرسیون لجستیک یک الگوریتم **یادگیری ماشین نظارت‌شده (Supervised Learning)** است که برای مسائل **طبقه‌بندی (Classification)** استفاده می‌شود.
#
# برخلاف رگرسیون خطی که مقدارهای پیوسته را پیش‌بینی می‌کند، رگرسیون لجستیک معمولاً **احتمال تعلق یک ورودی به یک کلاس** را محاسبه می‌کند.
#
# در حالت دودویی، خروجی می‌تواند یکی از دو مقدار باشد، مانند:
#
# - `0` یا `1`
# - `Yes` یا `No`
# - `True` یا `False`
#
# برای تبدیل خروجی خام مدل به یک مقدار احتمال بین ۰ و ۱، از **تابع سیگموید (Sigmoid Function)** استفاده می‌شود.
#
# ---
#
# ## انواع رگرسیون لجستیک
#
# ### 1. رگرسیون لجستیک دودویی (Binomial Logistic Regression)
#
# زمانی استفاده می‌شود که متغیر هدف فقط دو کلاس داشته باشد.
#
# مثلاً:
#
# - قبول / رد
# - بیمار / سالم
# - 0 / 1
#
# ---
#
# ### 2. رگرسیون لجستیک چندجمله‌ای (Multinomial Logistic Regression)
#
# زمانی استفاده می‌شود که متغیر هدف دارای سه یا بیشتر کلاس **بدون ترتیب ذاتی** باشد.
#
# مثلاً:
#
# - گربه
# - سگ
# - گوسفند
#
# در این حالت معمولاً از **تابع Softmax** استفاده می‌شود.
#
# ---
#
# ### 3. رگرسیون لجستیک ترتیبی (Ordinal Logistic Regression)
#
# زمانی استفاده می‌شود که کلاس‌ها دارای یک ترتیب طبیعی باشند.
#
# مثلاً:
#
# - کم
# - متوسط
# - زیاد
#
# در این حالت ترتیب بین کلاس‌ها اهمیت دارد.
#
# ---
#
# ## فرضیات رگرسیون لجستیک
#
# ### 1. مستقل بودن مشاهدات
#
# هر مشاهده باید مستقل از مشاهدات دیگر باشد.
#
# ### 2. متغیر وابسته دودویی
#
# در حالت معمول، متغیر هدف دو مقدار مانند `0` و `1` دارد.
#
# ### 3. خطی بودن Log-Odds
#
# متغیرهای مستقل باید رابطه‌ای خطی با **Log-Odds** متغیر وابسته داشته باشند.
#
# ### 4. نبود داده‌های پرت شدید
#
# داده‌های پرت شدید می‌توانند برآورد ضرایب مدل را تحت تأثیر قرار دهند.
#
# ### 5. اندازه نمونه مناسب
#
# داشتن تعداد مشاهدات کافی می‌تواند باعث برآوردهای پایدارتر و قابل‌اعتمادتر شود.
#
# ---
#
# # تابع Sigmoid
#
# تابع سیگموید یکی از اجزای اصلی رگرسیون لجستیک است.
#
# این تابع خروجی خام مدل را به مقداری بین `0` و `1` تبدیل می‌کند.
#
# فرمول تابع سیگموید:
#
# $$
# \sigma(z)=\frac{1}{1+e^{-z}}
# $$
#
# که در آن:
#
# $$
# z=w^Tx+b
# $$
#
# بنابراین:
#
# $$
# \hat{y}=\sigma(w^Tx+b)
# $$
#
# مقدار $\hat{y}$ را می‌توان به‌عنوان احتمال تعلق ورودی به کلاس ۱ در نظر گرفت.
#
# ### ویژگی‌های تابع Sigmoid
#
# وقتی:
#
# $$
# z\rightarrow+\infty
# $$
#
# آنگاه:
#
# $$
# \sigma(z)\rightarrow1
# $$
#
# و وقتی:
#
# $$
# z\rightarrow-\infty
# $$
#
# آنگاه:
#
# $$
# \sigma(z)\rightarrow0
# $$
#
# در نتیجه:
#
# $$
# 0<\sigma(z)<1
# $$
#
# ---
#
# ## آستانه تصمیم‌گیری
#
# معمولاً از مقدار `0.5` به‌عنوان آستانه استفاده می‌کنیم.
#
# اگر:
#
# $$
# P(y=1|x)\geq0.5
# $$
#
# آنگاه نمونه را کلاس ۱ در نظر می‌گیریم.
#
# اگر:
#
# $$
# P(y=1|x)<0.5
# $$
#
# آنگاه نمونه را کلاس ۰ در نظر می‌گیریم.
#
# ---
#
# # نحوه کار رگرسیون لجستیک
#
# ابتدا یک ترکیب خطی از ویژگی‌های ورودی محاسبه می‌کنیم:
#
# $$
# z=w^Tx+b
# $$
#
# یا به‌صورت بازشده:
#
# $$
# z=w_1x_1+w_2x_2+\cdots+w_mx_m+b
# $$
#
# که در آن:
#
# - $x_j$ = ویژگی $j$ام
# - $w_j$ = وزن مربوط به ویژگی $j$ام
# - $b$ = بایاس یا عرض از مبدأ
# - $z$ = خروجی خام مدل
#
# سپس مقدار $z$ وارد تابع Sigmoid می‌شود:
#
# $$
# p(x)=\sigma(z)
# $$
#
# بنابراین:
#
# $$
# p(x)=\frac{1}{1+e^{-(w^Tx+b)}}
# $$
#
# این مقدار احتمال کلاس ۱ است.
#
# برای کلاس ۰:
#
# $$
# P(y=0|x)=1-p(x)
# $$
#
# ---
#
# # معادله رگرسیون لجستیک و Odds
#
# در رگرسیون لجستیک، نسبت احتمال وقوع یک رویداد به احتمال عدم وقوع آن را **Odds** می‌نامیم:
#
# $$
# \text{Odds}=\frac{p(x)}{1-p(x)}
# $$
#
# در مدل لجستیک داریم:
#
# $$
# \frac{p(x)}{1-p(x)}=e^{w^Tx+b}
# $$
#
# با گرفتن لگاریتم طبیعی:
#
# $$
# \log\left(\frac{p(x)}{1-p(x)}\right)=w^Tx+b
# $$
#
# عبارت سمت چپ را **Log-Odds** یا **Logit** می‌نامیم.
#
# پس:
#
# $$
# \boxed{
# \text{Logit}(p)=w^Tx+b
# }
# $$
#
# یعنی رگرسیون لجستیک در واقع **Log-Odds را به‌صورت خطی با ویژگی‌های ورودی مدل می‌کند.**
#
# ---
#
# # تابع Likelihood در رگرسیون لجستیک
#
# هدف ما این است که وزن‌های $w$ و بایاس $b$ را طوری پیدا کنیم که **احتمال مشاهده داده‌های واقعی بیشینه شود.**
#
# برای هر مشاهده $i$ داریم:
#
# $$
# p_i=P(y_i=1|x_i)
# $$
#
# اگر:
#
# $$
# y_i=1
# $$
#
# احتمال مشاهده کلاس واقعی برابر $p_i$ است.
#
# اگر:
#
# $$
# y_i=0
# $$
#
# احتمال مشاهده کلاس واقعی برابر:
#
# $$
# 1-p_i
# $$
#
# است.
#
# بنابراین می‌توانیم هر دو حالت را در یک عبارت بنویسیم:
#
# $$
# p_i^{y_i}(1-p_i)^{1-y_i}
# $$
#
# برای تمام مشاهدات، تابع Likelihood برابر است با:
#
# $$
# L(w,b)=
# \prod_{i=1}^{n}
# p_i^{y_i}(1-p_i)^{1-y_i}
# $$
#
# هدف:
#
# $$
# \boxed{
# \max_{w,b} L(w,b)
# }
# $$
#
# یعنی پارامترهای $w$ و $b$ را طوری انتخاب کنیم که احتمال مشاهده داده‌های موجود بیشترین مقدار ممکن شود.
#
# ---
#
# # Log-Likelihood
#
# چون در تابع Likelihood تعداد زیادی احتمال در یکدیگر ضرب می‌شوند، گرفتن لگاریتم طبیعی محاسبات را ساده‌تر می‌کند.
#
# تابع Log-Likelihood:
#
# $$
# \ell(w,b)
# =
# \sum_{i=1}^{n}
# \left[
# y_i\log(p_i)
# +
# (1-y_i)\log(1-p_i)
# \right]
# $$
#
# هدف همچنان بیشینه کردن این تابع است:
#
# $$
# \boxed{
# \max_{w,b}\ell(w,b)
# }
# $$
#
# ---
#
# # گرادیان تابع Log-Likelihood
#
# برای پیدا کردن بهترین $w$ و $b$ می‌توان از **Gradient Ascent** استفاده کرد.
#
# گرادیان نسبت به وزن $w_j$ برابر است با:
#
# $$
# \boxed{
# \frac{\partial \ell}{\partial w_j}
# =
# \sum_{i=1}^{n}
# (y_i-p_i)x_{ij}
# }
# $$
#
# که در آن:
#
# - $y_i$ = مقدار واقعی
# - $p_i$ = احتمال پیش‌بینی‌شده توسط مدل
# - $x_{ij}$ = مقدار ویژگی $j$ام برای مشاهده $i$
# - $w_j$ = وزن مربوط به ویژگی $j$ام
#
# بنابراین می‌توانیم گرادیان را به‌صورت مفهومی این‌طور ببینیم:
#
# $$
# \text{Gradient}
# =
# \sum
# (\text{واقعی}-\text{پیش‌بینی})
# \times
# \text{ویژگی}
# $$
#
# سپس در Gradient Ascent پارامترها در جهت افزایش Log-Likelihood به‌روزرسانی می‌شوند:
#
# $$
# w_j
# \leftarrow
# w_j+
# \eta
# \frac{\partial\ell}{\partial w_j}
# $$
#
# که $\eta$ همان **Learning Rate** است.
#
# برای بایاس نیز:
#
# $$
# \frac{\partial\ell}{\partial b}
# =
# \sum_{i=1}^{n}(y_i-p_i)
# $$
#
# در نتیجه:
#
# $$
# b
# \leftarrow
# b+
# \eta
# \frac{\partial\ell}{\partial b}
# $$
#
# ### ایده اصلی
#
# در نهایت، الگوریتم به‌صورت تکراری $w$ و $b$ را تغییر می‌دهد تا:
#
# $$
# \text{Log-Likelihood}\uparrow
# $$
#
# یعنی احتمال داده‌هایی که واقعاً مشاهده شده‌اند، تا حد ممکن افزایش پیدا کند.
#
# رفرنس : https://www.geeksforgeeks.org/machine-learning/understanding-logistic-regression/

import numpy as np
#from sklearn.linear_model import LinearRegression استفاده از کتابخانه
from matplotlib.pylab import plt
x=[[1.0], [2.0], [3.0], [4.0], [5.0], [6.0]]
y=[0.0, 0.0, 0.0, 1.0, 1.0, 1.0]
def z(x, w, b):
    return w*x+b
def yhat_lg(x,w, b):
    return 1/(1+np.exp(-z(x,w,b)))
# با فرض این که خطا و وزن صفر باشد
y_rel=[yhat_lg(x[i][0], 0, 0) for i in range(len(x)) ]
print(f"intail predtion= {y_rel}")
# با استفاده از گرادیان
def as_gr(x, y, w, b): 
    return  sum(y[i] - yhat_lg(x[i][0], w,  b)  for i in range(len(y_rel))) ,sum((y[i] - yhat_lg(x[i][0], w,  b)) * x[i][0] for i in range(len(y_rel)))
def upw(w, agr, lr=0.1):
    return w + lr*agr
b, agr= as_gr(x, y, 0, 0)
wnew=upw(0, agr)
print(f'b grident={b}\n wold= {agr}\nudatew= {wnew}')
y_rel1=[yhat_lg(x[i][0], wnew, 0) for i in range(len(x)) ]
print(f"W={wnew} predtion= {np.round(y_rel1, 2)}")
b, agr1= as_gr(x, y,wnew, 0)
wnew1=upw(wnew, agr1)
print(f'b grident={b}\n w= {agr1}\nudatew= {wnew1}')
y_rel2=[yhat_lg(x[i][0], wnew1, 0) for i in range(len(x)) ]
print(f"W={wnew1} predtion= {np.round(y_rel2, 2)}")
lr=LinearRegression()
fit=lr.fit(x, y)
print(f"beta hat= {fit.coef_[0]:.2f}\nalaphahat = {fit.intercept_:.2f}")
beta_hat=fit.coef_[0]
alpha_hat=fit.intercept_
liner_yhat=[(alpha_hat + beta_hat*x[i][0]) for i in  range(len(x))]
print(yhat)
plt.scatter(x, y)
plt.plot(x, y)
plt.plot(x, liner_yhat)
plt.plot(x, y_rel)
plt.plot(x, y_rel1)
plt.plot(x, y_rel2)
plt.legend(["ponit data", "model logsticregression",  "model liner", "Initial Prediction w=0", f"w={np.round(wnew, 2)}", f"w={np.round(wnew1, 2)}"])
plt.show()

from sklearn.model_selection import train_test_split
from sklearn import datasets, linear_model, metrics

digits = datasets.load_digits()

X = digits.data
y = digits.target

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.4, random_state=1)

reg = linear_model.LogisticRegression(max_iter=10000, random_state=0)
reg.fit(X_train, y_train)

y_pred = reg.predict(X_test)

print(f"Logistic Regression model accuracy: {metrics.accuracy_score(y_test, y_pred) * 100:.2f}%")
