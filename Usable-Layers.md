---

# Usable Layers


Every model created with Dream-Creator and all 3 starter models all basically share the same layers.


---


The first set of layers are these. They have no sub layers.

```
conv1
conv1_relu
pool1
localresponsenorm1
conv2
conv2_relu
conv3
conv3_relu
localresponsenorm2
pool2
```

Every Mixed layer has branches composed of sub layers:

```
# Branch one        
conv_1x1
conv_1x1_relu

# Branch two
conv_3x3_reduce
conv_3x3_reduce_relu
conv_3x3
conv_3x3_relu

# Branch three
conv_5x5_reduce
conv_5x5_reduce_relu
conv_5x5
conv_5x5_relu

# Branch four
pool
pool_proj
pool_proj_relu
```

---