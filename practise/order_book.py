class Order:
    def __init__(self, order_id, side, price, quantity):
        self.order_id = order_id
        self.side = side
        self.price = price
        self.quantity = quantity

class OrderBook:
    def __init__(self):
        self.bids = []
        self.asks = []

    def submit(self, order):
        if order.side=="buy":

                while order.price >= self.asks[0].price :
                       filled= min(order.quantity ,self.asks[0].quantity)
                       order.quantity -= filled
                       self.asks[0].quantity -= filled
                       if self.asks[0].quantity == 0 :
                        self.asks.pop(0)
                       if order.quantity >0:
                          self.bids.append(order)

        elif order.side=="sell" :
            if order.order_id not in self.asks:
                self.asks.append(order)
                self.asks=sorted(self.asks,key=lambda x:x.price)
                if order.price <= self.bids[0].price :
                    while order.quantity - self.bids[0].quantity > 0 :
                        self.bids.pop(0)
                        order.quantity -= self.bids[0].quantity
                        if order.quantity == 0 :
                            self.asks.pop(0)
        return self.bids,self.asks
    # im a bit confused on what we should be returning





