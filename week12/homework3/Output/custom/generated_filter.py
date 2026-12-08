blue = channel(img, 2)
red = channel(img, 0)
green = channel(img, 1)
max_rg = maximum(red, green)
mask = blue > max_rg + 28
result = paint(img, mask, (255, 0, 160))
