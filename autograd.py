import torch
import matplotlib.pyplot as plt
import numpy as np

### learning how autograd works first:

x = torch.arange(4.0, requires_grad = True) # I start by making a tensor (why, how do I pick the range, requires_grad let's it know that I want to use the gradient function on it later? why do I have to enable it?) 

#print('Understanding how autograd works with a simple example first:')
#print('This is the tensor:', x)
#print('The gradient of the tensor is stored in x.grad (should be empty bc I didnt take the gradient:',x.grad) 

y = torch.dot(x,x) # making a dot product of x with itself, I see the tensor is being inputted in here

#print('The function is the dot product of x:',y) # gives value 14 which is true, then it also says grad_fn=<DotBackward>) which I don't understand

y.backward() # to find the gradient?

#print('Took the gradient, and now the values are stored in x.grad:',x.grad) # the gradients are stored in x.grad

### attempting the challenge

#print('Now attempting the challenge')

# first starting by defining the function given in the worksheet
def f(x):
    return torch.cos(7*x)**2 * torch.exp(-x)

# create the variable x which has to be numbers it can't just be a variable, and allow that you want to use the gradient function on it. the reason why we need requires_grad is because it tells the computer that x is a variable that we want to differentiate by, so don't replace the variable with the static number (i.e x = x and substitute 1 for that when doing calculations but make sure to keep the distinction above, instead of saying x = 1 and now forget that x is a variable and just treat it as the number 1, which means that when y is computed it will be a static number not a function, the gradient of which is just 0/none. we also use tensors because they have the infrastructure needed for machine learning because it handles all kinds of dimensions of arrays. 

#x = torch.tensor(1.0, requires_grad=True)

x = torch.linspace(-5,5,100, requires_grad = True) # linspace to make a set of 100 evenly spaced points from -5 to 5

#x = torch.arange(-5,5,0.1, requires_grad = True) # arange to make a set of points spaced by 0.1 from -5 to 5

# compute the function values, this is necessary because by computing the function values the computer sets up a process of how they computed it (called the forward pass) which it can then use to compute the derivative later. 
y = f(x)

# compute the derivative 

#y.backward() #this only works on scalar tensors so it would not work in this context. this just tells the computer to do the reverse of the function that it just did (by computing the function values) and apply the chain rule at each of the nodes in the graph it created when it did the forward pass. 

grad_y = torch.autograd.grad(y, x, grad_outputs = torch.ones_like(y), create_graph = False) #torch.ones_like(y) means weight each gradient input from x the same way so you are just doing a standard gradient essentially, and make it the same shape as y. For a standard gradient you would always do it this way. create_graph is false because we don't want to compute the second derivative, if we did want to then we would set it to be true and so it would create a computational graph similar to how it does for requires_grad (I don't know why they didn't just keep the name the same) anyhow it would just take up more time if we did that so this is more efficient. 

#print(x.grad) #the gradient function outputs with respect to x get stored in x.grad, this works with y.backward()

#print(grad_y[0]) #need to do y[0] because the grad_outputs returns a tuple which I don't really understand what that is, but it's like a big list that stores all the possible gradients and i guess they just leave the other columns empty for in case you have multiple variables, so for example if I had three variables then the first columbn [0] would store the gradients of the first variable and the second one would be in [1] and the third one would be in [2] and so on and so forth. 

### Now graph and compare to original 

# the tensors need to be converted to numpy so they can be plotted and we need to use detach to remove the gradient tracking, that's just the format of things.  
x_numpy = x.detach().numpy()
grad_numpy = grad_y[0].detach().numpy()

# define the analytical function

analytical = -(14*np.cos(7*x_numpy)*np.sin(7*x_numpy) + (np.cos(7*x_numpy))**2)*np.exp(-x_numpy)

# now we can create the plot
plt.figure(figsize=(10,6))
plt.plot(x_numpy, grad_numpy, label = "autodiff derivative")
plt.plot(x_numpy, analytical, linestyle = '--', label = "analytical derivative")
plt.xlabel('x')
plt.ylabel("f'(x)")
plt.title("autodiff vs analytical derivative of f(x) = cos(7x)^2 * e^(-x)")
plt.legend()
#plt.show()
plt.savefig('/home/odesmodes/ml4p/ps0/autodiff_vs_analytical.png')
