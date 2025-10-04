# accept the input params/data payload
# output the score, class and latency

from pydantic import BaseModel
from pydantic import EmailStr

class NLPDataInput(BaseModel):
    text: list[str]
    user_id: EmailStr
    
class ImagedataInput(BaseModel):
    url: list[str]
    user_id: EmailStr
    
class NLPDataOutput(BaseModel):
    model_name: str
    text: list[str]
    target: list[str]
    scores: list[float]
    prediction_time: int
    
class ImageDataOutput(BaseModel):
    model_name: str
    url: list[str]
    target: list[str]
    scores: list[float]
    prediction_time: int            
            
    
    