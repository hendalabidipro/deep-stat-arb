class Position:

    def __init__(self,ticker):
        self.ticker = ticker
        self.quantity=0
        self.avg_price=0.0


    def apply_trade(self,  trade):
        if trade.quantity < 0 :
            self.quantity += trade.quantity
        else:
            total_cost = self.quantity * self.avg_price + trade.quantity * trade.price
            self.quantity=trade.quantity+self.quantity
            self.avg_price=total_cost/self.quantity


