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

#self.bids=[Order(1,"buy",100,10),Order(3,'sell',200,50)]
#self.asks=[Order(2,"sell",90,10),Order(4,'sell',220,40)]
    def submit(self, order):
        if order.side=="bid" :
            self.bids.append(order)
            #here we need to sort it but according to the price
            self.bids = sorted(self.bids, key=lambda x: x.price)
        elif order.side=="ask" :
            self.asks.append(order)
            self.asks=sorted(self.asks,key=lambda x:x.price)

        #matching cases:
        if order.side=="bid":
            while order.quantity>=self.asks[-1].quantity  and order.price>=self.asks[-1].price :  #case where the price the buyer is willing to buy with is < the price the seller is willing to sell with + the the order fills all the quantity mMATCH
                self.asks.pop() #order submitted but the buyer still needs to buy more ? so in that case we pop the last order from asks and we check the new last one thsi should be done in a loop a WHILE loop to avoid redundant code when the quantity available is no lon
            # this loop will end when the price is no longer a match or the quantity is is now less now in case where the order.
            if order.quantity< self.asks[-1].quantity: # we add the remainder of the ask
                self.asks[-1].quantity -= order.quantity

        if order.side=="ask":  #the seller wants to sell so he will sell to the buyer who offers more the we check the quantity if the max price buyer doesn't have enough quantity and the price still a match we check the second one and so on so we need a while here and if the seller hathes less quantity to sell than what the max buyer is willing to buy the buyer will have the remainder quantity still tobe bought
            while order.price <= self.bids[0].price and order.quantity >= self.bids[0].quantity:
                self.bids.pop(0) #the order gets filled and he can check the next if the quantity is not enough
            if order.quantity< self.bids[0].quantity: #the quanity to sell is more then the quantity he  okay now i feel confused
                self.bids[0].quantity -= order.quantity







